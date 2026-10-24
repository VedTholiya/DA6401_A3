import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.dataset import get_dataloaders, PAD_IDX
from src.models import Encoder, Decoder, Seq2SeqModel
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


def train_one_epoch(model, dataloader, optimizer, criterion, teacher_forcing_ratio, device, max_norm=1.0):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in dataloader:
        src = batch['src'].to(device)
        tgt = batch['tgt'].to(device)

        optimizer.zero_grad()
        
        # outputs: [batch_size, tgt_len, vocab_size]
        outputs, _ = model(src, tgt, teacher_forcing_ratio=teacher_forcing_ratio)

        # Shift target by 1 to ignore <sos> token in loss calculation
        # outputs[:, 1:]: predictions for targets from position 1 to tgt_len - 1
        output_dim = outputs.size(-1)
        loss = criterion(
            outputs[:, 1:].reshape(-1, output_dim),
            tgt[:, 1:].reshape(-1)
        )

        loss.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        total_loss += loss.item()
        
        # Track predictions for accuracy
        preds = outputs[:, 1:].argmax(dim=-1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_targets.extend(tgt[:, 1:].detach().cpu().tolist())

    avg_loss = total_loss / len(dataloader)
    word_acc, _, _ = compute_word_accuracy(all_preds, all_targets, tgt_vocab=None)
    char_acc = compute_char_accuracy(all_preds, all_targets, tgt_vocab=None)

    return avg_loss, word_acc, char_acc


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)

            # Evaluate with 0.0 teacher forcing (autoregressive prediction)
            outputs, _ = model(src, tgt, teacher_forcing_ratio=0.0)

            output_dim = outputs.size(-1)
            loss = criterion(
                outputs[:, 1:].reshape(-1, output_dim),
                tgt[:, 1:].reshape(-1)
            )

            total_loss += loss.item()
            preds = outputs[:, 1:].argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(tgt[:, 1:].cpu().tolist())

    avg_loss = total_loss / len(dataloader)
    word_acc, _, _ = compute_word_accuracy(all_preds, all_targets, tgt_vocab=None)
    char_acc = compute_char_accuracy(all_preds, all_targets, tgt_vocab=None)

    return avg_loss, word_acc, char_acc


def run_training(config=None):
    """
    Main training function compatible with standalone execution and W&B Sweeps.
    """
    # If run under wandb sweep, wandb.init() has already run or is called here
    is_wandb_run = False
    if HAS_WANDB and wandb.run is not None:
        is_wandb_run = True
        run_cfg = wandb.config
    elif config is not None:
        run_cfg = config
    else:
        raise ValueError("No configuration provided to run_training()")

    set_seed(getattr(run_cfg, 'seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Paths
    train_path = getattr(run_cfg, 'train_path', 'dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.train.tsv')
    dev_path = getattr(run_cfg, 'dev_path', 'dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.dev.tsv')
    test_path = getattr(run_cfg, 'test_path', 'dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv')

    batch_size = int(getattr(run_cfg, 'batch_size', 64))

    # Dataloaders & Vocab
    train_loader, dev_loader, test_loader, src_vocab, tgt_vocab = get_dataloaders(
        train_path=train_path,
        dev_path=dev_path,
        test_path=test_path,
        batch_size=batch_size
    )

    print(f"Vocabularies: Source={len(src_vocab)} chars, Target={len(tgt_vocab)} chars")

    # Hyperparameters
    embedding_size = int(getattr(run_cfg, 'embedding_size', 128))
    hidden_size = int(getattr(run_cfg, 'hidden_size', 256))
    enc_layers = int(getattr(run_cfg, 'enc_layers', 2))
    dec_layers = int(getattr(run_cfg, 'dec_layers', 2))
    cell_type = str(getattr(run_cfg, 'cell_type', 'LSTM')).upper()
    bidirectional = bool(getattr(run_cfg, 'bidirectional', False))
    dropout = float(getattr(run_cfg, 'dropout', 0.2))
    use_attention = bool(getattr(run_cfg, 'use_attention', False))
    attention_type = str(getattr(run_cfg, 'attention_type', 'bahdanau')).lower()
    learning_rate = float(getattr(run_cfg, 'learning_rate', 0.001))
    optimizer_name = str(getattr(run_cfg, 'optimizer', 'adam')).lower()
    epochs = int(getattr(run_cfg, 'epochs', 10))
    initial_tf = float(getattr(run_cfg, 'teacher_forcing_ratio', 0.5))
    use_scheduled_tf = bool(getattr(run_cfg, 'scheduled_tf', False))

    # Build model
    encoder = Encoder(
        vocab_size=len(src_vocab),
        embedding_size=embedding_size,
        hidden_size=hidden_size,
        num_layers=enc_layers,
        cell_type=cell_type,
        bidirectional=bidirectional,
        dropout=dropout,
        pad_idx=PAD_IDX
    )

    enc_output_dim = hidden_size * (2 if bidirectional else 1)
    decoder = Decoder(
        vocab_size=len(tgt_vocab),
        embedding_size=embedding_size,
        hidden_size=hidden_size,
        enc_output_dim=enc_output_dim,
        num_layers=dec_layers,
        cell_type=cell_type,
        use_attention=use_attention,
        attention_type=attention_type,
        dropout=dropout,
        pad_idx=PAD_IDX
    )

    model = Seq2SeqModel(encoder, decoder, device=device).to(device)

    # Optimizer
    if optimizer_name == 'nadam':
        optimizer = optim.NAdam(model.parameters(), lr=learning_rate)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    best_val_word_acc = 0.0
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(
        checkpoint_dir,
        f"best_model_{'attn' if use_attention else 'vanilla'}_{cell_type}.pt"
    )

    print(f"\n--- Starting Training ({'Attention' if use_attention else 'Vanilla'} {cell_type}) ---")
    print(f"Enc Layers: {enc_layers}, Dec Layers: {dec_layers}, Hidden: {hidden_size}, Embed: {embedding_size}")
    print(f"Bidirectional: {bidirectional}, Dropout: {dropout}, LR: {learning_rate}\n")

    for epoch in range(1, epochs + 1):
        # Teacher forcing schedule
        if use_scheduled_tf:
            current_tf = max(0.2, initial_tf - 0.08 * (epoch - 1))
        else:
            current_tf = initial_tf

        train_loss, train_word_acc, train_char_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            teacher_forcing_ratio=current_tf,
            device=device
        )

        val_loss, val_word_acc, val_char_acc = evaluate(
            model=model,
            dataloader=dev_loader,
            criterion=criterion,
            device=device
        )

        # Save best model
        if val_word_acc > best_val_word_acc:
            best_val_word_acc = val_word_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_word_acc': val_word_acc,
                'config': {
                    'embedding_size': embedding_size,
                    'hidden_size': hidden_size,
                    'enc_layers': enc_layers,
                    'dec_layers': dec_layers,
                    'cell_type': cell_type,
                    'bidirectional': bidirectional,
                    'dropout': dropout,
                    'use_attention': use_attention,
                    'attention_type': attention_type
                },
                'src_vocab': src_vocab.to_dict(),
                'tgt_vocab': tgt_vocab.to_dict()
            }, best_checkpoint_path)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Word Acc: {train_word_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Word Acc: {val_word_acc:.2f}% | "
            f"TF: {current_tf:.2f}"
        )

        # W&B Logging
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
                'best_val_word_accuracy': best_val_word_acc
            })

    print(f"\nTraining Complete. Best Validation Word Accuracy: {best_val_word_acc:.2f}%")
    print(f"Saved best model checkpoint to: {best_checkpoint_path}")
    return model, best_val_word_acc


def main():
    parser = argparse.ArgumentParser(description="Train Transliteration Seq2Seq / Attention Model")
    parser.add_argument('--train_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.train.tsv')
    parser.add_argument('--dev_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.dev.tsv')
    parser.add_argument('--test_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv')

    parser.add_argument('--embedding_size', type=int, default=128)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--enc_layers', type=int, default=2)
    parser.add_argument('--dec_layers', type=int, default=2)
    parser.add_argument('--cell_type', type=str, default='LSTM', choices=['RNN', 'GRU', 'LSTM', 'rnn', 'gru', 'lstm'])
    parser.add_argument('--bidirectional', action='store_true')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--use_attention', action='store_true')
    parser.add_argument('--attention_type', type=str, default='bahdanau', choices=['bahdanau', 'luong'])

    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'nadam'])
    parser.add_argument('--teacher_forcing_ratio', type=float, default=0.5)
    parser.add_argument('--scheduled_tf', action='store_true')
    parser.add_argument('--seed', type=int, default=42)

    # W&B options
    parser.add_argument('--use_wandb', action='store_true', help="Enable Weights & Biases logging")
    parser.add_argument('--wandb_project', type=str, default='da6401-transliteration-v2')
    parser.add_argument('--wandb_entity', type=str, default=None)
    parser.add_argument('--wandb_run_name', type=str, default=None)

    args = parser.parse_args()

    if args.use_wandb and HAS_WANDB:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args)
        )

    run_training(args)

    if args.use_wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    main()
