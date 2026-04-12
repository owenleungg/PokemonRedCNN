import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import csv
import time
from pathlib import Path
from model import PokemonRedCNN
from ram_utils import RAM_DIM

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = _PROJECT_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_CSV = DATASET_DIR / "labels.csv"
CHECKPOINTS_DIR = _PROJECT_ROOT / "checkpoints"

# target classes (labels 0-7)
TARGET_CLASSES = ["up", "down", "left", "right", "a", "b", "start", "select"]

class PokemonRedDataset(Dataset):
    RAM_COLUMNS = [f"ram_{i}" for i in range(RAM_DIM)]

    def __init__(self, images_dir, labels_csv, transform=None):
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.samples = []  # (filename, label, ram_array)
        with open(labels_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row.get("filename", "").strip()
                if not filename:
                    continue
                label = int(row.get("label", 0))
                ram = [float(row.get(col, 0)) for col in self.RAM_COLUMNS]
                if (self.images_dir / filename).exists():
                    self.samples.append((filename, label, ram))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label, ram = self.samples[idx]
        img = Image.open(self.images_dir / filename).convert("L")
        if self.transform:
            img = self.transform(img)
        ram_tensor = torch.tensor(ram, dtype=torch.float32)
        return img, ram_tensor, label

# Helper Functions taken from Lab 2
###############################################################################

def get_data_loader(target_classes, batch_size, val_ratio=0.15, test_ratio=0.15):
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = PokemonRedDataset(IMAGES_DIR, LABELS_CSV, transform=transform)

    if len(dataset) == 0:
        raise FileNotFoundError(
            f"No samples in {DATASET_DIR}. Run record_gameplay.py first."
        )

    n = len(dataset)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train = n - n_val - n_test

    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, target_classes

###############################################################################
# Training
def get_model_name(name, batch_size, learning_rate, epoch):
    base = "model_{0}_bs{1}_lr{2}_epoch{3}".format(
        name, batch_size, learning_rate, epoch
    )
    return str(CHECKPOINTS_DIR / base)

# helper adapted from lab 5
def get_accuracy(model, data_loader):

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in data_loader:
            inputs_img, inputs_ram, labels = data
            logits = model(inputs_img, inputs_ram)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    model.train()
    return correct / total if total > 0 else 0.0


def evaluate(net, loader, criterion):
    """ Evaluate the network on the validation set.

     Args:
         net: PyTorch neural network object
         loader: PyTorch data loader for the validation set
         criterion: The loss function
     Returns:
         err: A scalar for the avg classification error over the validation set
         loss: A scalar for the average loss function over the validation set
     """
    total_loss = 0.0
    total_err = 0.0
    total_epoch = 0

    net.eval()
    for i, data in enumerate(loader, 0):
        inputs_img, inputs_ram, labels = data
        outputs = net(inputs_img, inputs_ram)
        loss = criterion(outputs, labels)
        _, predicted = torch.max(outputs.data, 1)
        total_err += (predicted != labels).sum().item()
        total_loss += loss.item()
        total_epoch += len(labels)
    err = float(total_err) / total_epoch
    loss = float(total_loss) / (i + 1)

    net.train()
    return err, loss


def evaluate_checkpoint_on_folder(
    checkpoint_path: Path,
    data_dir: Path,
    batch_size: int = 64,
):
    """Classification error and loss on all rows in data_dir/images + labels.csv."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = CHECKPOINTS_DIR / checkpoint_path
    images_dir = data_dir / "images"
    labels_csv = data_dir / "labels.csv"
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = PokemonRedDataset(images_dir, labels_csv, transform=transform)
    if len(dataset) == 0:
        raise FileNotFoundError(
            f"No samples found under {data_dir} (need images/ and labels.csv)."
        )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    net = PokemonRedCNN()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    criterion = nn.CrossEntropyLoss()
    err, loss = evaluate(net, loader, criterion)
    acc = 1.0 - err
    print(
        f"Samples: {len(dataset)} | Error: {err:.4f} | Accuracy: {acc:.4f} | Avg loss: {loss:.4f}"
    )
    return err, loss


###############################################################################
# Training Curve
def plot_training_curve(path):
    """ Plots the training curve for a model run, given the csv files
    containing the train/validation error/loss.

    Args:
        path: The base path of the csv files produced during training
    """
    import matplotlib.pyplot as plt
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = CHECKPOINTS_DIR / path_obj
    path = str(path_obj)
    train_err = np.loadtxt("{}_train_err.csv".format(path))
    val_err = np.loadtxt("{}_val_err.csv".format(path))
    train_loss = np.loadtxt("{}_train_loss.csv".format(path))
    val_loss = np.loadtxt("{}_val_loss.csv".format(path))
    plt.title("Train vs Validation Error")
    n = len(train_err) # number of epochs
    plt.plot(range(1,n+1), train_err, label="Train")
    plt.plot(range(1,n+1), val_err, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Error")
    plt.legend(loc='best')
    plt.show()
    plt.title("Train vs Validation Loss")
    plt.plot(range(1,n+1), train_loss, label="Train")
    plt.plot(range(1,n+1), val_loss, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc='best')
    plt.show()

def train_net(
    net,
    batch_size=64,
    learning_rate=0.01,
    num_epochs=30,
    train_loader=None,
    val_loader=None,
    test_loader=None,
):
    ########################################################################
    # Train a classifier on 8 Pokemon Red actions
    target_classes = TARGET_CLASSES
    ########################################################################
    # Fixed PyTorch random seed for reproducible result
    torch.manual_seed(1000)
    ########################################################################
    # Obtain the PyTorch data loader objects to load batches of the datasets
    if train_loader is None or val_loader is None:
        train_loader, val_loader, test_loader, classes = get_data_loader(
            target_classes, batch_size
        )
    ########################################################################
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9)
    ########################################################################
    # Set up some numpy arrays to store the training/test loss/erruracy
    train_err = np.zeros(num_epochs)
    train_loss = np.zeros(num_epochs)
    val_err = np.zeros(num_epochs)
    val_loss = np.zeros(num_epochs)
    ########################################################################
    # Train the network
    # Loop over the data iterator and sample a new batch of training data
    # Get the output from the network, and optimize our loss function.
    start_time = time.time()
    for epoch in range(num_epochs):  # loop over the dataset multiple times
        total_train_loss = 0.0
        total_train_err = 0.0
        total_epoch = 0
        for i, data in enumerate(train_loader, 0):
            # Get the inputs
            inputs_img, inputs_ram, labels = data
            # Zero the parameter gradients
            optimizer.zero_grad()
            # Forward pass, backward pass, and optimize
            outputs = net(inputs_img, inputs_ram)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            # Calculate the statistics
            # Find the index of the maximum logit for each image in the batch
            _, predicted = torch.max(outputs.data, 1)
            # Count how many do NOT match the label (to get error)
            corr = (predicted != labels)
            total_train_err += int(corr.sum())
            total_train_loss += loss.item()
            total_epoch += len(labels)
        train_err[epoch] = float(total_train_err) / total_epoch
        train_loss[epoch] = float(total_train_loss) / (i+1)
        val_err[epoch], val_loss[epoch] = evaluate(net, val_loader, criterion)
        print(("Epoch {}: Train err: {}, Train loss: {} |"+
               "Validation err: {}, Validation loss: {}").format(
                   epoch + 1,
                   train_err[epoch],
                   train_loss[epoch],
                   val_err[epoch],
                   val_loss[epoch]))
        # Save the current model (checkpoint) to a file
        model_path = get_model_name(net.name, batch_size, learning_rate, epoch)
        torch.save(net.state_dict(), model_path)
    print('Finished Training')
    end_time = time.time()
    elapsed_time = end_time - start_time
    print("Total time elapsed: {:.2f} seconds".format(elapsed_time))
    # Write the train/test loss/err into CSV file for plotting later
    epochs = np.arange(1, num_epochs + 1)
    np.savetxt("{}_train_err.csv".format(model_path), train_err)
    np.savetxt("{}_train_loss.csv".format(model_path), train_loss)
    np.savetxt("{}_val_err.csv".format(model_path), val_err)
    np.savetxt("{}_val_loss.csv".format(model_path), val_loss)
    if test_loader is not None:
        test_acc = get_accuracy(net, test_loader)
        print(f"Test set accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate PokemonRedCNN.")
    parser.add_argument(
        "--plot",
        type=str,
        metavar="PATH",
    )
    parser.add_argument(
        "--eval-hidden",
        type=str,
        metavar="CHECKPOINT",
    )
    parser.add_argument(
        "--eval-main",
        type=str,
        metavar="CHECKPOINT",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="hidden_dataset",
    )
    args = parser.parse_args()

    if args.plot is not None:
        plot_training_curve(args.plot)
    elif args.eval_main is not None or args.eval_hidden is not None:
        if args.eval_main is not None:
            print("=== Main dataset (dataset/) ===", flush=True)
            evaluate_checkpoint_on_folder(args.eval_main, _PROJECT_ROOT / "dataset")
        if args.eval_hidden is not None:
            print("=== Holdout (see --dataset-dir) ===", flush=True)
            evaluate_checkpoint_on_folder(
                args.eval_hidden, _PROJECT_ROOT / args.dataset_dir
            )
    else:
        net = PokemonRedCNN()
        train_net(net, batch_size=64, learning_rate=0.01, num_epochs=30)