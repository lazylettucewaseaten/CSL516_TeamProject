
import datetime
import logging
import os
import time

import numpy as np
import torch

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from model import CMPX
from train import train
from evaluate import evaluate
from util import load_data, separate_data, set_baseline

#rabdom seed 
np.random.seed(123)
torch.manual_seed(123)

#cli arguments
parser = ArgumentParser(
    "LCC4GC-CUDA",
    formatter_class=ArgumentDefaultsHelpFormatter,
    conflict_handler="resolve",
)

parser.add_argument("--batch_size", default=4, type=int,
                    help="Batch size")
parser.add_argument("--dataset", default="PTC",
                    help="Dataset name: COLLAB, IMDBBINARY, IMDBMULTI, "
                         "DD, NCI1, NCI109, PTC, PROTEINS")
parser.add_argument("--dropout", default=0.5, type=float,
                    help="Dropout rate")
parser.add_argument("--edge_cmp", default=0, type=int,
                    help="Enable edge-level compression (0/1)")
parser.add_argument("--edge_info", default=0, type=int,
                    help="Enable LGC line-graph view (0/1)")
parser.add_argument("--epochs", default=50, type=int,
                    help="Number of training epochs")
parser.add_argument("--folds", default=10, type=int,
                    help="K for K-fold cross-validation")
parser.add_argument("--hidden_size", default=1024, type=int,
                    help="Transformer feedforward hidden size "
                         "[128, 256, 512, 1024]")
parser.add_argument("--K", default=1, type=int,
                    help="Number of GNN (Transformer) layers [1, 2, 3]")
parser.add_argument("--learning_rate", default=1e-4, type=float,
                    help="Learning rate [5e-5, 1e-4, 5e-4, 1e-3]")
parser.add_argument("--s", default=4, type=int,
                    help="Number of sampled neighbors [4, 8, 16]")
parser.add_argument("--model", default="CMPX",
                    help="Model architecture")
parser.add_argument("--node_cmp", default=0, type=int,
                    help="Enable LCC node-level coarsening (0/1)")
parser.add_argument("--name", default="run1",
                    help="Experiment name tag")
parser.add_argument("--root", default="./",
                    help="Project root directory")
parser.add_argument("--T", default=1, type=int,
                    help="Number of Transformer attention steps [1, 2, 3, 4]")
parser.add_argument("--cmp_type", default="cmpx",
                    help="Coarsening algorithm type (cmpx = LCC4GC)")
parser.add_argument("--std", default=0, type=float,
                    help="Noise injection ratio")
parser.add_argument("--age", default=0, type=float,
                    help="Edge removal ratio")
parser.add_argument("--test_size", default=1000, type=int,
                    help="Synthetic TEST dataset node count")
parser.add_argument("--baseline", default=0, type=int,
                    help="Use PyTorch baseline (1) instead of optimized CUDA (0)")

args = parser.parse_args()

#devicee
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(123)
print(f"\n{'='*60}")
print(f"  LCC4GC CUDA — Device: {device}")
print(f"{'='*60}\n")

#saving logs in the logs folder
logs_dir = os.path.abspath(os.path.join(args.root, "logs"))
os.makedirs(logs_dir, exist_ok=True)

logging.basicConfig(filemode='a')
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
fh = logging.FileHandler(os.path.join(logs_dir, "info.log"))
fh.setLevel(logging.INFO)
fh.setFormatter(fmt)
logs = logging.getLogger()
logs.setLevel(logging.INFO)
logs.addHandler(fh)

logs.info(f"Device: {device}")
logs.info(f"Args: {args}")


#  load data
print("─" * 60)
degree4label = False

# Set baseline mode before loading data
if args.baseline == 1:
    set_baseline(True)
    # print(">>> BASELINE MODE: Using PyTorch KGC (no custom CUDA)")
else:
    print(">>")
    # print(">>> OPTIMIZED MODE: Using custom CUDA kernels")

t0 = time.time()
origin, graphs, line_graphs, num_classes = load_data(
    args, args.dataset, degree4label
)
t1 = time.time()
print(f"Total preprocessing time: {t1 - t0:.2f}s")
print("─" * 60)

#  k fold splits
train_set, test_set = separate_data(origin, args.folds)
feature_size = origin[0].feature_nodes.shape[1]


model = CMPX(
    args,
    dropout=args.dropout,
    feature_size=feature_size,
    hidden_size=args.hidden_size,
    num_ATT_layers=args.T,
    num_classes=num_classes,
    num_GNN_layers=args.K,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
batches_per_epoch = int((len(train_set) - 1) / args.batch_size) + 1
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=batches_per_epoch, gamma=0.1
)

total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: {model.name} | Params: {total_params:,}")
print(f"Feature dim: {feature_size} | Classes: {num_classes}")
print(f"K={args.K}  T={args.T}  s={args.s}  hidden={args.hidden_size}")
print(f"LCC={args.node_cmp}  LGC={args.edge_info}\n")


out_dir = os.path.join("logs", args.dataset)
os.makedirs(out_dir, exist_ok=True)
out_file = open(
    os.path.join(out_dir, f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}.txt"),
    'w'
)

avg_loss_history = []
max_valid_idx = -1
max_valid_acc = 0
min_valid_bias = 100
all_test_accs = []

for epoch in range(args.epochs):
    epoch_times = []
    epoch_losses = []
    epoch_valid_accs = []
    epoch_test_accs = []

    logs.info(f"── Epoch {epoch} ──")

    for fold in range(args.folds):
        # ---- Build fold splits ----
        train_fold = [[], None, None]
        test_fold = [[], None, None]
        valid_fold = [[], None, None]

        train_fold[0] = [origin[x] for x in train_set[fold]]
        test_fold[0] = [origin[x] for x in test_set[fold]]

        # Split train into train/valid (9:1)
        sub_train, sub_valid = separate_data(train_fold[0], 9)
        valid_fold[0] = [train_fold[0][x] for x in sub_valid[0]]
        train_fold[0] = [train_fold[0][x] for x in sub_train[0]]

        if args.node_cmp == 1 and graphs is not None:
            train_fold[1] = [graphs[x] for x in train_set[fold]]
            test_fold[1] = [graphs[x] for x in test_set[fold]]
            valid_fold[1] = [train_fold[1][x] for x in sub_valid[0]]
            train_fold[1] = [train_fold[1][x] for x in sub_train[0]]

        if (args.edge_info == 1 or args.edge_cmp == 1) and line_graphs is not None:
            train_fold[2] = [line_graphs[x] for x in train_set[fold]]
            test_fold[2] = [line_graphs[x] for x in test_set[fold]]
            valid_fold[2] = [train_fold[2][x] for x in sub_valid[0]]
            train_fold[2] = [train_fold[2][x] for x in sub_train[0]]

        # ---- Train ----
        t_start = time.time()
        train_loss, _, _ = train(
            model, train_fold[0], train_fold[1], train_fold[2],
            num_classes, args, optimizer, device
        )

        # ---- Validate ----
        valid_acc = evaluate(
            model, valid_fold[0], valid_fold[1], valid_fold[2], args, device
        )

        # ---- Test ----
        test_acc = evaluate(
            model, test_fold[0], test_fold[1], test_fold[2], args, device
        )
        t_end = time.time()

        epoch_times.append(t_end - t_start)
        epoch_losses.append(train_loss)
        epoch_valid_accs.append(valid_acc)
        epoch_test_accs.append(test_acc)

        logs.info(
            f"  fold {fold}: train={len(train_fold[0])} "
            f"valid={len(valid_fold[0])} test={len(test_fold[0])} "
            f"time={t_end - t_start:.2f}s loss={train_loss:.4f} "
            f"valid_acc={valid_acc * 100:.2f}% "
            f"test_acc={test_acc * 100:.2f}%"
        )

    # ---- Epoch summary ----
    avg_time = np.mean(epoch_times)
    avg_loss_history.append(np.mean(epoch_losses))
    avg_acc = round(np.mean(epoch_valid_accs) * 100, 2)
    bias = round(np.std(epoch_valid_accs) * 100, 2)

    if avg_acc > max_valid_acc or (avg_acc == max_valid_acc and bias <= min_valid_bias):
        max_valid_idx = epoch
        max_valid_acc = avg_acc
        min_valid_bias = bias

    all_test_accs.append(epoch_test_accs)

    print(f"Epoch {epoch:3d} | time={avg_time:.1f}s | "
          f"loss={avg_loss_history[-1]:.4f} | "
          f"valid={avg_acc:.2f}±{bias:.2f}% | "
          f"test={np.mean(epoch_test_accs)*100:.2f}%")
    logs.info(f"Epoch {epoch}: avg time/loss/acc = "
              f"{avg_time:.2f}/{avg_loss_history[-1]:.4f}/{avg_acc:.2f}±{bias:.2f}")

    # Learning rate schedule
    if epoch > 5 and avg_loss_history[-1] > np.mean(avg_loss_history[-6:-1]):
        scheduler.step()

    out_file.write(f"epoch\t{epoch}\tvalid_acc\t{avg_acc}\tbias\t{bias}\n")

#final results
best_acc = round(np.mean(all_test_accs[max_valid_idx]) * 100, 2)
best_bias = round(np.std(all_test_accs[max_valid_idx]) * 100, 2)

print(f"\n{'='*60}")
print(f"  Best epoch: {max_valid_idx}")
print(f"  Test accuracy: {best_acc:.2f} ± {best_bias:.2f}%")
print(f"{'='*60}\n")

out_file.write(f"best_epoch\t{max_valid_idx}\t"
               f"best_test_acc\t{best_acc}\t"
               f"best_test_bias\t{best_bias}\n")
out_file.close()
logs.info(f"Done. Best test acc = {best_acc}±{best_bias} @ epoch {max_valid_idx}")
