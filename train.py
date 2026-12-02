import os
import time
import math
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import get_dataloaders, PAD_IDX
from src.models import build_model, count_parameters
from src.utils.metrics import compute_word_accuracy, compute_char_accuracy

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_lr_scheduler(optimizer, total_steps, warmup_steps, schedule="cosine"):
    if schedule == "constant" or total_steps <= 0:
        return optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    criterion,
    teacher_forcing_ratio,
    device,
    max_norm=1.0,
    use_bf16=False,
):
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    amp_enabled = use_bf16 and device.type == "cuda"
    t0 = time.perf_counter()

    for batch in dataloader:
        src = batch['src'].to(device, non_blocking=True)
        tgt = batch['tgt'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            outputs, _ = model(src, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
            output_dim = outputs.size(-1)
            loss = criterion(
                outputs[:, 1:].reshape(-1, output_dim),
                tgt[:, 1:].reshape(-1),
            )

        loss.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        total_samples += src.size(0)

        preds = outputs[:, 1:].argmax(dim=-1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_targets.extend(tgt[:, 1:].detach().cpu().tolist())

    elapsed = time.perf_counter() - t0
    avg_loss = total_loss / max(1, len(dataloader))
    word_acc, _, _ = compute_word_accuracy(all_preds, all_targets)
    char_acc = compute_char_accuracy(all_preds, all_targets)
    words_per_sec = total_samples / max(1e-6, elapsed)

    return avg_loss, word_acc, char_acc, elapsed, words_per_sec


def evaluate(model, dataloader, criterion, device, use_bf16=False, max_len=40):
    """
    Computes apples-to-apples teacher-forced validation loss AND honest
    autoregressive greedy word/char accuracy across all model families.
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    amp_enabled = use_bf16 and device.type == "cuda"

    with torch.no_grad():
        for batch in dataloader:
            src = batch['src'].to(device, non_blocking=True)
            tgt = batch['tgt'].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs, _ = model(src, tgt, teacher_forcing_ratio=1.0)
                output_dim = outputs.size(-1)
                loss = criterion(
                    outputs[:, 1:].reshape(-1, output_dim),
                    tgt[:, 1:].reshape(-1),
                )
                greedy_preds, _ = model.decode_greedy(src, max_len=max_len)

            total_loss += loss.item()
            all_preds.extend(greedy_preds.cpu().tolist())
            all_targets.extend(tgt[:, 1:].cpu().tolist())

    avg_loss = total_loss / max(1, len(dataloader))
    word_acc, _, _ = compute_word_accuracy(all_preds, all_targets)
    char_acc = compute_char_accuracy(all_preds, all_targets)

    return avg_loss, word_acc, char_acc


def _get_cfg(cfg, key, default):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, 'get'):
        try:
            val = cfg.get(key, default)
            return default if val is None else val
        except TypeError:
            pass
    val = getattr(cfg, key, default)
    return default if val is None else val


def run_training(config=None):
    """
    Unified training entry point supporting:
      - Vanilla Seq2Seq, Attention Seq2Seq, Transformer, and xLSTM
      - Dakshina (TSV) and Aksharantar (single/multilingual CSV)
      - bf16 mixed precision (CUDA & AMD ROCm), warmup+cosine LR, label smoothing
      - Crash/timeout-safe checkpointing (`best.pt` + `last.pt`) and `--resume`
      - Optional W&B logging & Sweeps
    """
    is_wandb_run = False
    if HAS_WANDB and wandb.run is not None:
        is_wandb_run = True
        run_cfg = wandb.config
    elif config is not None:
        run_cfg = config
    else:
        raise ValueError("No configuration provided to run_training()")

    seed = int(_get_cfg(run_cfg, 'seed', 42))
    set_seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_bf16 = bool(_get_cfg(run_cfg, 'bf16', False))
    if use_bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        print("Warning: bf16 requested but not supported on this GPU; falling back to fp32.")
        use_bf16 = False

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({gpu_name}) | bf16={use_bf16}")

    # Dataset configuration
    dataset_type = str(_get_cfg(run_cfg, 'dataset_type', 'dakshina')).lower()
    train_path = _get_cfg(run_cfg, 'train_path', 'dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.train.tsv')
    dev_path = _get_cfg(run_cfg, 'dev_path', 'dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.dev.tsv')
    test_path = _get_cfg(run_cfg, 'test_path', 'dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv')
    aksharantar_root = _get_cfg(run_cfg, 'aksharantar_root', 'aksharantar_sampled/aksharantar_sampled')
    languages = _get_cfg(run_cfg, 'languages', None)
    if isinstance(languages, str):
        languages = [x.strip() for x in languages.split(',') if x.strip()]

    batch_size = int(_get_cfg(run_cfg, 'batch_size', 64))
    num_workers = int(_get_cfg(run_cfg, 'num_workers', 0))
    max_train_samples = _get_cfg(run_cfg, 'max_train_samples', None)
    max_dev_samples = _get_cfg(run_cfg, 'max_dev_samples', None)

    train_loader, dev_loader, _, src_vocab, tgt_vocab = get_dataloaders(
        train_path=train_path,
        dev_path=dev_path,
        test_path=test_path,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type=dataset_type,
        aksharantar_root=aksharantar_root,
        languages=languages,
        max_train_samples=max_train_samples,
        max_dev_samples=max_dev_samples,
    )
    print(f"Dataset: {dataset_type} | Train={len(train_loader.dataset)} | Dev={len(dev_loader.dataset)} | SrcVocab={len(src_vocab)} | TgtVocab={len(tgt_vocab)}")

    # Architecture resolution (backward compatible with --use_attention)
    arch = str(_get_cfg(run_cfg, 'arch', '')).lower()
    use_attention = bool(_get_cfg(run_cfg, 'use_attention', False))
    if not arch:
        arch = 'attention' if use_attention else 'vanilla'
    if arch == 'attention':
        use_attention = True

    cell_type = str(_get_cfg(run_cfg, 'cell_type', 'LSTM')).upper()
    model_cfg = {
        'arch': arch,
        'embedding_size': int(_get_cfg(run_cfg, 'embedding_size', 128)),
        'hidden_size': int(_get_cfg(run_cfg, 'hidden_size', 256)),
        'd_model': int(_get_cfg(run_cfg, 'd_model', _get_cfg(run_cfg, 'hidden_size', 256))),
        'num_heads': int(_get_cfg(run_cfg, 'num_heads', 4)),
        'd_ff': _get_cfg(run_cfg, 'd_ff', None),
        'enc_layers': int(_get_cfg(run_cfg, 'enc_layers', 2)),
        'dec_layers': int(_get_cfg(run_cfg, 'dec_layers', 2)),
        'cell_type': cell_type,
        'bidirectional': bool(_get_cfg(run_cfg, 'bidirectional', False)),
        'dropout': float(_get_cfg(run_cfg, 'dropout', 0.2)),
        'use_attention': use_attention,
        'attention_type': str(_get_cfg(run_cfg, 'attention_type', 'bahdanau')).lower(),
        'pos_encoding': str(_get_cfg(run_cfg, 'pos_encoding', 'sinusoidal')).lower(),
        'xlstm_variant': str(_get_cfg(run_cfg, 'xlstm_variant', 'hybrid')).lower(),
        'use_cross_attn': bool(_get_cfg(run_cfg, 'use_cross_attn', True)),
        'dataset_type': dataset_type,
        'languages': languages,
    }

    model = build_model(model_cfg, len(src_vocab), len(tgt_vocab), device)
    total_params, trainable_params = count_parameters(model)
    print(f"Built architecture: {arch.upper()} | Total Params: {total_params:,} ({trainable_params:,} trainable)")

    # Optimization
    learning_rate = float(_get_cfg(run_cfg, 'learning_rate', 0.001))
    weight_decay = float(_get_cfg(run_cfg, 'weight_decay', 0.01 if arch in ('transformer', 'xlstm') else 0.0))
    optimizer_name = str(_get_cfg(run_cfg, 'optimizer', 'adamw' if arch in ('transformer', 'xlstm') else 'adam')).lower()
    epochs = int(_get_cfg(run_cfg, 'epochs', 15))
    initial_tf = float(_get_cfg(run_cfg, 'teacher_forcing_ratio', 0.5))
    use_scheduled_tf = bool(_get_cfg(run_cfg, 'scheduled_tf', False))
    label_smoothing = float(_get_cfg(run_cfg, 'label_smoothing', 0.1 if arch in ('transformer', 'xlstm') else 0.0))
    lr_schedule = str(_get_cfg(run_cfg, 'lr_schedule', 'cosine' if arch in ('transformer', 'xlstm') else 'constant')).lower()
    warmup_epochs = float(_get_cfg(run_cfg, 'warmup_epochs', 1.0 if arch in ('transformer', 'xlstm') else 0.0))

    if optimizer_name == 'nadam':
        optimizer = optim.NAdam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_epochs * steps_per_epoch)
    scheduler = _make_lr_scheduler(optimizer, total_steps, warmup_steps, schedule=lr_schedule)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    # Checkpoint directory per run
    default_run_name = f"{arch}_{cell_type if arch in ('vanilla', 'attention') else (model_cfg['xlstm_variant'] if arch == 'xlstm' else model_cfg['pos_encoding'])}"
    run_name = str(_get_cfg(run_cfg, 'run_name', '') or default_run_name)
    checkpoint_root = str(_get_cfg(run_cfg, 'checkpoint_dir', 'checkpoints'))
    run_ckpt_dir = os.path.join(checkpoint_root, run_name)
    os.makedirs(run_ckpt_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(run_ckpt_dir, "best.pt")
    last_checkpoint_path = os.path.join(run_ckpt_dir, "last.pt")

    start_epoch = 1
    best_val_word_acc = -1.0
    history = []
    prev_avg_epoch_time = 0.0
    prev_peak_vram = 0.0

    resume = bool(_get_cfg(run_cfg, 'resume', False))
    if resume and os.path.exists(last_checkpoint_path):
        ckpt = torch.load(last_checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt and ckpt['scheduler_state_dict'] is not None:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_val_word_acc = ckpt.get('best_val_word_acc', -1.0)
        history = ckpt.get('history', [])
        prev_avg_epoch_time = ckpt.get('avg_epoch_time_s', 0.0)
        prev_peak_vram = ckpt.get('peak_vram_mb', 0.0)
        print(f"Resumed from {last_checkpoint_path} at epoch {start_epoch} (best val acc: {best_val_word_acc:.2f}%)")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"\n--- Training [{run_name}] ({arch.upper()}) for {epochs} epochs ---")
    total_train_time = 0.0

    for epoch in range(start_epoch, epochs + 1):
        if arch in ('transformer', 'xlstm'):
            current_tf = 1.0
        elif use_scheduled_tf:
            current_tf = max(0.2, initial_tf - 0.05 * (epoch - 1))
        else:
            current_tf = initial_tf

        train_loss, train_word_acc, train_char_acc, epoch_time, words_per_sec = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            teacher_forcing_ratio=current_tf,
            device=device,
            use_bf16=use_bf16,
        )
        total_train_time += epoch_time

        val_loss, val_word_acc, val_char_acc = evaluate(
            model=model,
            dataloader=dev_loader,
            criterion=eval_criterion,
            device=device,
            use_bf16=use_bf16,
        )

        peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
        current_lr = optimizer.param_groups[0]['lr']

        epoch_record = {
            'epoch': epoch,
            'train_loss': round(train_loss, 4),
            'train_word_acc': round(train_word_acc, 2),
            'val_loss': round(val_loss, 4),
            'val_word_acc': round(val_word_acc, 2),
            'val_char_acc': round(val_char_acc, 2),
            'epoch_time_s': round(epoch_time, 2),
            'words_per_sec': round(words_per_sec, 1),
            'lr': current_lr,
        }
        history.append(epoch_record)

        ckpt_payload = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_word_acc': val_word_acc,
            'best_val_word_acc': max(best_val_word_acc, val_word_acc),
            'total_params': total_params,
            'peak_vram_mb': peak_vram_mb,
            'avg_epoch_time_s': total_train_time / max(1, epoch - start_epoch + 1),
            'config': model_cfg,
            'src_vocab': src_vocab.to_dict(),
            'tgt_vocab': tgt_vocab.to_dict(),
            'history': history,
        }

        torch.save(ckpt_payload, last_checkpoint_path)

        improved = ""
        if val_word_acc > best_val_word_acc:
            best_val_word_acc = val_word_acc
            ckpt_payload['best_val_word_acc'] = best_val_word_acc
            torch.save(ckpt_payload, best_checkpoint_path)
            improved = " *"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Word Acc: {val_word_acc:.2f}% | Val Char Acc: {val_char_acc:.2f}% | "
            f"Time: {epoch_time:.1f}s ({words_per_sec:.0f} w/s) | LR: {current_lr:.2e}{improved}"
        )

        if is_wandb_run:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_word_acc': train_word_acc,
                'train_char_acc': train_char_acc,
                'val_loss': val_loss,
                'val_word_accuracy': val_word_acc,
                'val_char_accuracy': val_char_acc,
                'teacher_forcing_ratio': current_tf,
                'best_val_word_accuracy': best_val_word_acc,
                'epoch_time_s': epoch_time,
                'words_per_sec': words_per_sec,
                'peak_vram_mb': peak_vram_mb,
                'lr': current_lr,
            })

    ran_epochs = max(0, epochs - start_epoch + 1)
    avg_epoch_time = (total_train_time / ran_epochs) if ran_epochs > 0 else prev_avg_epoch_time
    final_peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if (device.type == "cuda" and ran_epochs > 0) else prev_peak_vram

    summary = {
        'run_name': run_name,
        'arch': arch,
        'total_params': total_params,
        'best_val_word_acc': round(best_val_word_acc, 2),
        'total_train_time_s': round(total_train_time, 2),
        'avg_epoch_time_s': round(avg_epoch_time, 2),
        'peak_vram_mb': round(final_peak_vram, 1),
        'best_checkpoint': best_checkpoint_path,
        'config': model_cfg,
    }
    with open(os.path.join(run_ckpt_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTraining Complete [{run_name}]. Best Val Word Acc: {best_val_word_acc:.2f}% | Checkpoint: {best_checkpoint_path}")
    return model, summary


def main():
    parser = argparse.ArgumentParser(description="Train Transliteration Models (Vanilla, Attention, Transformer, xLSTM)")

    # Architecture
    parser.add_argument('--arch', type=str, default='', choices=['', 'vanilla', 'attention', 'transformer', 'xlstm'])
    parser.add_argument('--run_name', type=str, default='')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--resume', action='store_true', help="Resume from checkpoints/<run_name>/last.pt if available")

    # Data
    parser.add_argument('--dataset_type', type=str, default='dakshina', choices=['dakshina', 'aksharantar'])
    parser.add_argument('--train_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.train.tsv')
    parser.add_argument('--dev_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.dev.tsv')
    parser.add_argument('--test_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv')
    parser.add_argument('--aksharantar_root', type=str, default='aksharantar_sampled/aksharantar_sampled')
    parser.add_argument('--languages', type=str, default='hin', help="Comma-separated Aksharantar language codes (e.g. hin,mar,guj)")
    parser.add_argument('--max_train_samples', type=int, default=None)
    parser.add_argument('--max_dev_samples', type=int, default=None)

    # Shared / RNN hyperparameters
    parser.add_argument('--embedding_size', type=int, default=128)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--enc_layers', type=int, default=2)
    parser.add_argument('--dec_layers', type=int, default=2)
    parser.add_argument('--cell_type', type=str, default='LSTM', choices=['RNN', 'GRU', 'LSTM', 'rnn', 'gru', 'lstm'])
    parser.add_argument('--bidirectional', action='store_true')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--use_attention', action='store_true')
    parser.add_argument('--attention_type', type=str, default='bahdanau', choices=['bahdanau', 'luong'])

    # Transformer & xLSTM hyperparameters
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--d_ff', type=int, default=None)
    parser.add_argument('--pos_encoding', type=str, default='sinusoidal', choices=['sinusoidal', 'rope'])
    parser.add_argument('--xlstm_variant', type=str, default='hybrid', choices=['hybrid', 'mlstm', 'slstm'])
    parser.add_argument('--no_cross_attn', action='store_true', help="Disable cross-attention in xLSTM decoder")

    # Optimization
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw', 'nadam'])
    parser.add_argument('--lr_schedule', type=str, default='cosine', choices=['cosine', 'constant'])
    parser.add_argument('--warmup_epochs', type=float, default=1.0)
    parser.add_argument('--label_smoothing', type=float, default=0.0)
    parser.add_argument('--teacher_forcing_ratio', type=float, default=0.5)
    parser.add_argument('--scheduled_tf', action='store_true')
    parser.add_argument('--bf16', action='store_true', help="Enable bfloat16 mixed precision (CUDA & AMD ROCm)")
    parser.add_argument('--seed', type=int, default=42)

    # W&B
    parser.add_argument('--use_wandb', action='store_true', help="Enable Weights & Biases logging")
    parser.add_argument('--wandb_project', type=str, default='da6401-transliteration-v2')
    parser.add_argument('--wandb_entity', type=str, default=None)
    parser.add_argument('--wandb_run_name', type=str, default=None)

    args = parser.parse_args()
    args.use_cross_attn = not args.no_cross_attn

    if args.use_wandb and HAS_WANDB:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name or args.run_name or None,
            config=vars(args),
            resume="allow" if args.resume else None,
        )

    run_training(args)

    if args.use_wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    main()
