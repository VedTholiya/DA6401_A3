import argparse
import wandb
from train import run_training

# 1. Sweep Configuration for Vanilla Seq2Seq (Question 2)
VANILLA_SWEEP_CONFIG = {
    'method': 'bayes',
    'metric': {
        'name': 'val_word_accuracy',
        'goal': 'maximize'
    },
    'parameters': {
        'embedding_size': {'values': [32, 64, 128, 256]},
        'hidden_size': {'values': [64, 128, 256, 512]},
        'enc_layers': {'values': [1, 2, 3]},
        'dec_layers': {'values': [1, 2, 3]},
        'cell_type': {'values': ['RNN', 'GRU', 'LSTM']},
        'bidirectional': {'values': [False, True]},
        'dropout': {'values': [0.1, 0.2, 0.3, 0.4]},
        'learning_rate': {'values': [0.001, 0.0005, 0.0001]},
        'batch_size': {'values': [32, 64, 128]},
        'epochs': {'value': 10},
        'optimizer': {'values': ['adam', 'nadam']},
        'teacher_forcing_ratio': {'values': [0.3, 0.5, 0.7]},
        'use_attention': {'value': False}
    }
}

# 2. Sweep Configuration for Attention Seq2Seq (Question 5)
ATTENTION_SWEEP_CONFIG = {
    'method': 'bayes',
    'metric': {
        'name': 'val_word_accuracy',
        'goal': 'maximize'
    },
    'parameters': {
        'embedding_size': {'values': [64, 128, 256]},
        'hidden_size': {'values': [128, 256, 512]},
        'enc_layers': {'values': [1, 2]},
        'dec_layers': {'values': [1, 2]},
        'cell_type': {'values': ['GRU', 'LSTM']},
        'bidirectional': {'values': [False, True]},
        'attention_type': {'values': ['bahdanau', 'luong']},
        'dropout': {'values': [0.1, 0.2, 0.3]},
        'learning_rate': {'values': [0.001, 0.0005]},
        'batch_size': {'values': [64, 128]},
        'epochs': {'value': 10},
        'optimizer': {'values': ['adam']},
        'teacher_forcing_ratio': {'values': [0.5, 0.7]},
        'scheduled_tf': {'values': [False, True]},
        'use_attention': {'value': True}
    }
}


def sweep_agent_worker():
    # wandb.init() is automatically called by wandb.agent()
    with wandb.init() as run:
        run_training()


def main():
    parser = argparse.ArgumentParser(description="Run W&B Sweeps for Transliteration Models")
    parser.add_argument('--type', type=str, default='vanilla', choices=['vanilla', 'attention'],
                        help="Which sweep to run: vanilla (Q2) or attention (Q5)")
    parser.add_argument('--project', type=str, default='da6401-transliteration-v2')
    parser.add_argument('--entity', type=str, default=None)
    parser.add_argument('--count', type=int, default=25, help="Number of runs to execute in this agent")
    parser.add_argument('--sweep_id', type=str, default=None, help="Attach to existing sweep ID if already created")

    args = parser.parse_args()

    config = ATTENTION_SWEEP_CONFIG if args.type == 'attention' else VANILLA_SWEEP_CONFIG

    if args.sweep_id:
        sweep_id = args.sweep_id
        print(f"Connecting to existing sweep ID: {sweep_id}")
    else:
        sweep_id = wandb.sweep(config, project=args.project, entity=args.entity)
        print(f"Created new {args.type} sweep with ID: {sweep_id}")

    print(f"Starting W&B agent for {args.count} runs...")
    wandb.agent(sweep_id, function=sweep_agent_worker, count=args.count, project=args.project, entity=args.entity)


if __name__ == '__main__':
    main()
