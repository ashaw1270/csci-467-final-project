import os
os.environ["SCIPY_ARRAY_API"] = "1"

import argparse
import csv
import math
import re
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image
# Install scikit-learn >=1.9 in the environment before running.
from sklearn import config_context
from sklearn.callback import ProgressBar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm


def create_bins(num_bins=None, bins=None, max_age=85, device='cuda'):
    """
    Return the bin edges, or None if each integer age is its own class.
    `bins` is custom bins, `num_bins` returns equal width bins from 0 to max_age.
    """
    if bins is not None:
        return torch.as_tensor(bins, dtype=torch.float32, device=device)
    if num_bins is not None:
        return torch.linspace(0, max_age, num_bins + 1, device=device)
    return None


def ages_to_classes(ages, bins):
    """Convert ages to class labels."""
    if bins is None:
        return ages.float().round().long()

    # Remove first and last bin edges for torch.bucketize
    return torch.bucketize(ages.float(), bins[1:-1], right=True)


def classes_to_ages(classes, bins):
    """Convert class labels to ages using the midpoint of each bin."""
    if bins is None:
        return classes.float()
    midpoints = (bins[:-1] + bins[1:]) / 2
    return midpoints[classes]


def predict_classes_and_ages(probs, labels, bins, ev=False):
    """
    Given probabilities over the classes in `labels`, return the predicted classes and ages.
    If ev is False, the prediction is the argmax class, with age as the bin's midpoint.
    If ev is True, the predicted age is the expected value of the distribution, and the predicted
    class is the one containing that age.
    """
    if ev:
        # Expected value of the distribution
        ages = probs.float() @ classes_to_ages(labels, bins)
        return ages_to_classes(ages, bins), ages
    classes = labels[probs.argmax(1)]
    return classes, classes_to_ages(classes, bins)


home_dir = '/home1/adshaw'
img_path = home_dir + '/UTKFace'
model_path = home_dir + '/models'


def split_data(ages, max_age=85):
    """
    Discard examples older than max_age, then split into 80/10/10 train/dev/test,
    stratified by age.
    """
    kept = np.where(ages <= max_age)[0]
    train_indices, other_indices = train_test_split(
        kept, test_size=0.2, stratify=ages[kept], random_state=42
    )
    dev_indices, test_indices = train_test_split(
        other_indices, test_size=0.5, stratify=ages[other_indices], random_state=42
    )
    return [torch.from_numpy(indices) for indices in (train_indices, dev_indices, test_indices)]


img_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.9, 1.1),
        interpolation=T.InterpolationMode.BILINEAR
    ),
    T.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.1
    )
])


class NormalizedDataset(Dataset):
    """Keep images as CPU bytes; normalize one image when it is requested."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y, age, gender, race = self.dataset[i]
        return x.float().div_(255.0), y, age, gender, race


class AugmentedDataset(Dataset):
    """Applies a random transform to each image."""
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y, age, gender, race = self.dataset[i]
        return self.transform(x), y, age, gender, race


def load_data(
    for_sklearn=False, batch_size=32, num_bins=None, bins=None,
    max_age=85, augment=False, img_dir=img_path
):
    """
    Read the images in img_dir, taking each age, gender, and race from its filename
    (e.g. 25_0_1_2017.jpg is age 25, gender 0, race 1).
    Keep the data with ages up to max_age, split 80/10/10 into train/dev/test, stratified by age.
    Returns train, dev, and test DataLoaders, which yield (image, class, age, gender, race) batches.
    The class is the age bin if bins or num_bins is given (see create_bins), otherwise the age itself.
    If augment is True, img_transform is applied to the training images.
    If for_sklearn is True, instead return flattened X, raw ages y, gender, and race
    for train, then dev, then test.
    With augment, this adds one augmented copy of each training image, doubling the training set.
    """
    filename_re = re.compile(r'^(\d+)_([01])_([0-4])_')

    # Sort so the train/dev/test splits are the same every run
    # Different machines may load in the files in a different order
    files = sorted(file for file in Path(img_dir).iterdir() if file.suffix.lower() == '.jpg')

    images = []
    ages = []
    genders = []
    races = []
    num_invalid = 0

    for file in tqdm(files, desc='Loading images'):
        match = filename_re.search(file.name)
        if match is None:
            num_invalid += 1
            continue

        with Image.open(file) as img:
            images.append(np.array(img))
        age = int(match.group(1))
        gender = int(match.group(2))
        race = int(match.group(3))
        ages.append(age)
        genders.append(gender)
        races.append(race)

    print('Num invalid filenames:', num_invalid)

    X = torch.from_numpy(np.stack(images))
    del images

    y = torch.tensor(ages, dtype=torch.int8)
    gender = torch.tensor(genders, dtype=torch.int8)
    race = torch.tensor(races, dtype=torch.int8)
    splits = split_data(y.numpy(), max_age)

    if for_sklearn:
        # The full-matrix GPU softmax baseline retains its original behavior.
        X = X.to('cuda:0', dtype=torch.float32).div_(255.0)
        y, gender, race = (tensor.to('cuda:0') for tensor in (y, gender, race))
        y = y.to(torch.float32)
        X_train, X_dev, X_test = (X[idx] for idx in splits)
        y_train, y_dev, y_test = (y[idx] for idx in splits)
        gender_train, gender_dev, gender_test = (gender[idx] for idx in splits)
        race_train, race_dev, race_test = (race[idx] for idx in splits)

        if augment:
            # Add one augmented copy of each training image
            # Sklearn needs all preprocessing to happen beforehand
            n = len(X_train)
            X_train = torch.cat([X_train, X_train])
            y_train = torch.cat([y_train, y_train])
            gender_train = torch.cat([gender_train, gender_train])
            race_train = torch.cat([race_train, race_train])
            for i in tqdm(range(n, 2*n), desc='Augmenting'):
                # img_transform expects RGB channels first
                X_train[i] = img_transform(X_train[i].permute(2, 0, 1)).permute(1, 2, 0)

        # Flatten the images for sklearn
        X_train, X_dev, X_test = (images.reshape(len(images), -1) for images in (X_train, X_dev, X_test))
        return (X_train, y_train, gender_train, race_train,
                X_dev, y_dev, gender_dev, race_dev,
                X_test, y_test, gender_test, race_test)

    bins = create_bins(num_bins, bins, max_age, device=y.device)
    classes = ages_to_classes(y, bins)

    # Put RGB channels first instead of last
    train_set, dev_set, test_set = (
        NormalizedDataset(TensorDataset(
            X[indices].permute(0, 3, 1, 2).contiguous(), classes[indices],
            y[indices], gender[indices], race[indices]
        ))
        for indices in splits
    )
    if augment:
        train_set = AugmentedDataset(train_set, img_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, dev_loader, test_loader


def softmax_regression(
    X_train,
    y_train,
    X_dev,
    y_dev,
    bins=None,
    num_bins=None,
    max_age=85,
    save_path=None,
    max_iter=1000,
    C=1.0,
    ev=False
):
    """
    Perform softmax regression on the image data.
    If bins or num_bins is provided, separate ages into bins instead of individual ages.
    Default is each integer age is its own class.
    If ev is True, predict the expected age under the predicted distribution instead of the argmax.
    Returns {'train': {'acc': ..., 'rmse': ...}, 'dev': {...}}.
    """
    bins = create_bins(num_bins, bins, max_age, device=y_train.device)
    splits = {'train': (X_train, y_train), 'dev': (X_dev, y_dev)}

    # Tells scikit-learn to work with GPUs
    with config_context(array_api_dispatch=True):
        model = LogisticRegression(max_iter=max_iter, C=C, random_state=42)
        model.set_callbacks(ProgressBar())
        model.fit(X_train, ages_to_classes(y_train, bins))

        results = {}
        for name, (X, y) in splits.items():
            if ev:
                labels = torch.as_tensor(model.classes_, device=X.device).long()
                pred, pred_ages = predict_classes_and_ages(model.predict_proba(X), labels, bins, ev=True)
            else:
                pred = model.predict(X).long()
                pred_ages = classes_to_ages(pred, bins)
            acc = (pred == ages_to_classes(y, bins)).float().mean().item()
            # Although RMSE is not usually used for classification,
            # we use it here to see how many years off the predicted age is
            rmse = torch.sqrt(torch.mean((pred_ages - y.float()) ** 2)).item()
            results[name] = {'acc': acc, 'rmse': rmse}

        if save_path is not None:
            # save trained model
            joblib.dump(model, save_path)

    return results


def train_softmax(
    num_bins=None, bins=None, max_age=85, augment=False,
    max_iter=1000, C=1.0, save_path=None, ev=False, img_dir=img_path
):
    """Load the data and train a softmax regression model."""
    X_train, y_train, _, _, X_dev, y_dev, _, _, _, _, _, _ = load_data(
        for_sklearn=True, max_age=max_age, augment=augment, img_dir=img_dir
    )

    results = softmax_regression(
        X_train, y_train, X_dev, y_dev, bins=bins, num_bins=num_bins,
        max_age=max_age, save_path=save_path, max_iter=max_iter, C=C, ev=ev
    )

    for name, metrics in results.items():
        print(f"{name} acc {metrics['acc']:.3f}, {name} RMSE {metrics['rmse']:.2f}")
    return results


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class AgeCNN(nn.Module):
    def __init__(self, width=32, dropout=0.3, num_bins=None, bins=None, max_age=85):
        super().__init__()
        bins = create_bins(num_bins, bins, max_age, device='cpu')
        self.register_buffer('bins', bins, persistent=False)
        num_classes = max_age + 1 if bins is None else len(bins) - 1

        self.features = nn.Sequential(
            conv_block(3, width), conv_block(width, width), nn.MaxPool2d(2),
            conv_block(width, 2*width), conv_block(2*width, 2*width), nn.MaxPool2d(2),
            conv_block(2*width, 4*width), conv_block(4*width, 4*width), nn.MaxPool2d(2),
            conv_block(4*width, 8*width), conv_block(8*width, 8*width), nn.MaxPool2d(2),
            conv_block(8*width, 8*width),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(8*width, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def cnn_predict(model, out, ev=False):
    """Return the predicted classes and ages from the CNN's logits (`out`)."""
    labels = torch.arange(out.shape[1], device=out.device)
    return predict_classes_and_ages(out.softmax(1) if ev else out, labels, model.bins, ev)


def make_criterion(loss_type='ce', bins=None, sigma=2.0, lambda_reg=1.0):
    """
    Return a function criterion(logits, y, age) giving the mean loss over the batch,
    where y is the class label and age is the actual age.
    'ce': cross-entropy with one-hot class labels.
    'soft': cross-entropy with a Gaussian label distribution (DLDL). The target probability
        of each class is proportional to exp(-(k - age)**2 / (2 * sigma**2)),
        where k is the class's age (from classes_to_ages, i.e. the bin midpoint if binned).
    'soft-joint': 'soft' plus lambda_reg times the mean absolute error between the
        expected age under the predicted distribution and the actual age (DLDL-v2).
    """
    if loss_type == 'ce':
        return lambda logits, y, age: F.cross_entropy(logits, y)

    def criterion(logits, y, age):
        labels = torch.arange(logits.shape[1], device=logits.device)
        age_values = classes_to_ages(labels, bins).to(logits.dtype)
        age = age.to(logits.dtype)
        # Softmax normalizes the Gaussian without underflowing when sigma is small relative to bin width
        targets = F.softmax(-0.5 * ((age_values[None, :] - age[:, None]) / sigma) ** 2, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        total = -(targets * log_probs).sum(dim=1).mean()
        if loss_type == 'soft-joint':
            predicted_ages = (log_probs.exp() * age_values[None, :]).sum(dim=1)
            total = total + lambda_reg * F.l1_loss(predicted_ages, age)
        return total

    return criterion


@torch.no_grad()
def evaluate(model, loader, ev=False, criterion=None):
    """criterion is from make_criterion (default: cross-entropy)."""
    model.eval()
    criterion = criterion or make_criterion()
    total_loss, correct, sq_err, n = 0.0, 0, 0, 0
    for x, y, age, _, _ in loader:
        # y is the class label, age is the actual age
        x, y, age = x.cuda(), y.cuda(), age.cuda()
        out = model(x)
        total_loss += criterion(out, y, age).item() * len(y)
        pred, pred_ages = cnn_predict(model, out, ev)
        correct += (pred == y).sum().item()
        sq_err += ((pred_ages - age.float()) ** 2).sum().item()
        n += len(y)
    return {'loss': total_loss / n, 'acc': correct / n, 'rmse': math.sqrt(sq_err / n)}


@torch.no_grad()
def evaluate_both(model, loader, criterion):
    """Evaluate argmax and expected value using the same forward pass."""
    model.eval()
    total_loss, n = 0.0, 0
    correct = {False: 0, True: 0}
    sq_err = {False: 0.0, True: 0.0}
    for x, y, age, _, _ in loader:
        x, y, age = x.cuda(), y.cuda(), age.cuda()
        out = model(x)
        total_loss += criterion(out, y, age).item() * len(y)
        for use_ev in (False, True):
            pred, pred_ages = cnn_predict(model, out, use_ev)
            correct[use_ev] += (pred == y).sum().item()
            sq_err[use_ev] += ((pred_ages - age.float()) ** 2).sum().item()
        n += len(y)
    return {
        use_ev: {'loss': total_loss / n, 'acc': correct[use_ev] / n,
                 'rmse': math.sqrt(sq_err[use_ev] / n)}
        for use_ev in (False, True)
    }


def train_cnn(
    num_bins=None, bins=None, max_age=85, augment=False, batch_size=32,
    epochs=60, lr=3e-3, weight_decay=5e-4, width=32, dropout=0.3,
    checkpoint='cnn.pt', rmse_csv='rmse.csv', rmse_plot='rmse.png', ev=False,
    loss_type='ce', sigma=2.0, lambda_reg=1.0, img_dir=img_path,
    report_both=False, save_best=False
):
    """
    Load the data and train a CNN.
    If ev is True, predict the expected age under the predicted distribution instead of the argmax.
    loss_type is 'ce', 'soft', or 'soft-joint' (see make_criterion).
    """
    train_loader, dev_loader, _ = load_data(
        batch_size=batch_size, num_bins=num_bins, bins=bins, max_age=max_age,
        augment=augment, img_dir=img_dir
    )
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True

    model = AgeCNN(width, dropout, num_bins, bins, max_age).cuda()

    criterion = make_criterion(loss_type, model.bins, sigma, lambda_reg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader), pct_start=0.15
    )

    config = dict(width=width, dropout=dropout, max_age=max_age,
                  bins=None if model.bins is None else model.bins.tolist())
    train_rmses, dev_rmses = [], []
    train_accs, dev_accs = [], []
    start = time.time()
    pbar = tqdm(total=epochs * len(train_loader))
    best_rmse = float('inf')
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, sq_err, n = 0.0, 0, 0, 0
        for x, y, age, _, _ in train_loader:
            # y is the class label, age is the actual age
            x, y, age = x.cuda(), y.cuda(), age.cuda()

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y, age)
            loss.backward()
            optimizer.step()
            scheduler.step()

            pred, pred_ages = cnn_predict(model, out.detach(), ev)
            running_loss += loss.item()
            correct += (pred == y).sum().item()
            sq_err += ((pred_ages - age.float()) ** 2).sum().item()
            n += len(y)
            pbar.update()

        train_loss = running_loss / len(train_loader)
        train_rmse = (sq_err / n) ** 0.5
        train_acc = correct / n
        dev = evaluate(model, dev_loader, ev, criterion)
        train_rmses.append(train_rmse)
        dev_rmses.append(dev['rmse'])
        train_accs.append(train_acc)
        dev_accs.append(dev['acc'])
        pbar.set_postfix(loss=f'{train_loss:.3f}')
        pbar.write(f"epoch {epoch}: train loss {train_loss:.4f}, train RMSE {train_rmse:.2f}, dev RMSE {dev['rmse']:.2f}, "
                   f"train acc {train_acc:.3f}, dev acc {dev['acc']:.3f}")
        improved = dev['rmse'] < best_rmse
        if improved:
            best_rmse = dev['rmse']
            best_epoch = epoch
        if not save_best or improved:
            torch.save({
                'model': model.state_dict(), 'config': config,
                'epoch': epoch, 'dev_rmse': dev['rmse'], 'ev': ev,
            }, checkpoint)
    pbar.close()

    selected_epoch = best_epoch if save_best else epochs
    if save_best:
        saved = torch.load(checkpoint, map_location=next(model.parameters()).device,
                           weights_only=True)
        model.load_state_dict(saved['model'])
        print(f"Restored best checkpoint: epoch {selected_epoch}, dev RMSE {best_rmse:.4f}")

    epoch_nums = range(1, epochs + 1)
    with open(rmse_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_rmse', 'dev_rmse'])
        writer.writerows(zip(epoch_nums, train_rmses, dev_rmses))

    fig, ax1 = plt.subplots()
    ax1.plot(epoch_nums, train_rmses, color='C0', label='train RMSE')
    ax1.plot(epoch_nums, dev_rmses, color='C1', label='dev RMSE')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('RMSE (years)')
    ax2 = ax1.twinx()  # second y-axis on the right for accuracy
    ax2.plot(epoch_nums, train_accs, color='C0', linestyle='--', label='train acc')
    ax2.plot(epoch_nums, dev_accs, color='C1', linestyle='--', label='dev acc')
    ax2.set_ylabel('accuracy')
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines])
    fig.savefig(rmse_plot, dpi=150, bbox_inches='tight')
    plt.close(fig)

    clean_train_set = train_loader.dataset
    if isinstance(clean_train_set, AugmentedDataset):
        clean_train_set = clean_train_set.dataset
    clean_train_loader = DataLoader(clean_train_set, batch_size=batch_size, shuffle=False)
    if report_both:
        train_metrics = evaluate_both(model, clean_train_loader, criterion)
        dev_metrics = evaluate_both(model, dev_loader, criterion)
        predictions = {
            use_ev: {'train': train_metrics[use_ev], 'dev': dev_metrics[use_ev]}
            for use_ev in (False, True)
        }
        results = {**predictions[ev], 'prediction_results': predictions}
        for use_ev, metrics in predictions.items():
            method = 'expected value' if use_ev else 'argmax'
            print(f"Final {method}: train acc {metrics['train']['acc']:.4f}, "
                  f"train RMSE {metrics['train']['rmse']:.2f}, "
                  f"dev acc {metrics['dev']['acc']:.4f}, dev RMSE {metrics['dev']['rmse']:.2f}")
    else:
        results = {
            'train': evaluate(model, clean_train_loader, ev, criterion),
            'dev': evaluate(model, dev_loader, ev, criterion),
        }
        for split in ('train', 'dev'):
            metrics = results[split]
            print(f"Selected checkpoint {split}: acc {metrics['acc']:.4f}, RMSE {metrics['rmse']:.4f}")
    results['selected_epoch'] = selected_epoch
    dev = results['dev']
    elapsed_hours = (time.time() - start) / 3600
    print(f"dev acc {dev['acc']:.3f}, dev RMSE {dev['rmse']:.2f}")
    print(f'took {elapsed_hours:.2f} h')
    return model, results, elapsed_hours


RESULT_FIELDS = [
    'completed_at', 'model', 'binning', 'max_age', 'augment', 'ev',
    'loss', 'sigma', 'lambda_reg', 'max_iter', 'C', 'epochs',
    'batch_size', 'lr', 'weight_decay', 'width', 'dropout',
    'train_loss', 'train_acc', 'train_rmse',
    'dev_loss', 'dev_acc', 'dev_rmse',
    'elapsed_hours', 'model_file', 'checkpoint_selection', 'selected_epoch',
    'selection_prediction',
]


def append_experiment_result(csv_path, settings, results):
    """Append one completed experiment and its final train/dev metrics to a CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        with csv_path.open(newline='') as f:
            if next(csv.reader(f)) != RESULT_FIELDS:
                raise ValueError('CSV header differs; use a new results file for this tuning run.')

    row = {field: '' for field in RESULT_FIELDS}
    row.update(settings)
    row['completed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    for split in ('train', 'dev'):
        for metric in ('loss', 'acc', 'rmse'):
            if metric in results[split]:
                row[f'{split}_{metric}'] = results[split][metric]

    with csv_path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f'Appended experiment results to {csv_path}')


def load_model(checkpoint="age_cnn.pt"):
    ckpt = torch.load(checkpoint)
    model = AgeCNN(**ckpt["config"]).cuda()
    model.load_state_dict(ckpt["model"])
    return model.eval()


@torch.no_grad()
def predict(model, loader):
    model.eval()
    return torch.cat([model(x.cuda()).softmax(1).cpu() for x, _, _, _, _ in loader])


@torch.no_grad()
def evaluate_model_metrics(model, train_loader, dev_loader, ev=False):
    """
    Computes train/dev accuracy and the percentage of examples predicted
    correctly or within ±1 age group of the true label.
    If ev is True, the predicted group is the one containing the expected age.
    """
    model.eval()

    def calculate_metrics(loader):
        total = 0
        correct = 0
        within_one = 0

        for x, y, _, _, _ in loader:
            x, y = x.cuda(), y.cuda()
            outputs = model(x)
            preds, _ = cnn_predict(model, outputs, ev)

            # Absolute differences between predicted and true bins
            diffs = torch.abs(preds - y)

            correct += (diffs == 0).sum().item()
            within_one += (diffs <= 1).sum().item()
            total += len(y)

        accuracy = correct / total
        tolerance_accuracy = within_one / total
        return accuracy, tolerance_accuracy

    train_acc, train_within_one = calculate_metrics(train_loader)
    dev_acc, dev_within_one = calculate_metrics(dev_loader)

    print(f"Train Accuracy: {train_acc:.4f} | Within 1 Group: {train_within_one:.4f}")
    print(f"Dev Accuracy:   {dev_acc:.4f} | Within 1 Group: {dev_within_one:.4f}")


@torch.no_grad()
def plot_prediction(model, image, ev=False):
    """Plot the model's softmax probability distribution for a given image."""
    model.eval()
    x, y, age, _, _ = image
    actual_class = y.item()
    actual_age = age.item()

    # Compute softmax probabilities
    device = next(model.parameters()).device
    logits = model(x.unsqueeze(0).to(device))
    probs = logits.softmax(dim=1).squeeze(0).cpu().numpy()

    num_classes = len(probs)
    predicted_class, predicted_age = cnn_predict(model, logits, ev)
    predicted_class, predicted_age = predicted_class.item(), predicted_age.item()

    # Create labels for each class
    if model.bins is None:
        labels = np.arange(num_classes)
    else:
        bins = model.bins.cpu().numpy()
        labels = [
            f'{int(np.ceil(bins[i]))}-{int(np.ceil(bins[i+1])) - 1}'
            for i in range(num_classes)
        ]
        labels[-1] = f'{int(np.ceil(bins[-2]))}-{int(bins[-1])}'

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 4),
        gridspec_kw={'width_ratios': [1, 3]}
    )

    # Show image
    img = x.permute(1, 2, 0).cpu().numpy()
    ax1.imshow(img)
    ax1.set_title(f'Actual age: {actual_age}')
    ax1.axis('off')

    # Plot probability distribution
    ax2.bar(np.arange(num_classes), probs, color='C0',
            label='Softmax probability')

    # Show true class
    ax2.bar(actual_class, probs[actual_class], color='C2',
            label='Actual class')
    ax2.axvline(actual_class, color='C2', linestyle='--',
                alpha=0.7)

    if model.bins is None:
        ax2.set_xticks(np.arange(0, num_classes, 5))
        ax2.set_xlabel('Age')
    else:
        ax2.set_xticks(np.arange(num_classes))
        ax2.set_xticklabels(labels, rotation=45)
        ax2.set_xlabel('Age group')

    ax2.set_ylabel('Probability')
    if ev:
        ax2.set_title(f'Predicted (expected value): {predicted_age:.1f}')
    else:
        ax2.set_title(f'Predicted: {labels[predicted_class]}')
    ax2.set_xlim(-0.5, num_classes - 0.5)
    ax2.legend()

    plt.tight_layout()
    plt.show()

    print(f'Actual age: {actual_age}')
    if ev:
        print(f'Predicted age (expected value): {predicted_age:.2f}')
    print(f'Predicted age/group: {labels[predicted_class]}')
    print(f'Prediction confidence: {probs[predicted_class]:.2%}')


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--out-dir', default=model_path,
                        help='directory where models and plots are saved')
    common.add_argument('--img-dir', default=img_path,
                        help='directory containing the UTKFace JPG images')
    common.add_argument('--results-csv', default=None,
                        help='aggregate results file (default: <out-dir>/experiment_results.csv)')
    bin_args = common.add_mutually_exclusive_group()
    bin_args.add_argument('--num-bins', type=int, default=None,
                          help='number of equal-width age bins (default: each age is its own class)')
    bin_args.add_argument('--bins', type=float, nargs='+', default=None,
                          help='custom age bin edges, e.g. --bins 0 13 20 40 65 85')
    common.add_argument('--max-age', type=int, default=85,
                        help='discard examples older than this age')
    common.add_argument('--augment', action='store_true',
                        help='randomly flip, rotate, shift, scale, and color jitter training images')
    common.add_argument('--ev', action='store_true',
                        help='predict the expected age under the predicted distribution '
                             'instead of the most likely class')
    parser = argparse.ArgumentParser(description='Train an age classifier on UTKFace.')
    subparsers = parser.add_subparsers(dest='model', required=True)

    softmax = subparsers.add_parser('softmax', parents=[common], help='softmax regression')
    softmax.add_argument('--max-iter', type=int, default=1000)
    softmax.add_argument('--C', type=float, default=1.0, help='inverse regularization strength')
    softmax.add_argument('--save-path', default=None,
                         help='where to save the model (default: <out-dir>/softmax_<bins>_C-<C>.joblib)')

    cnn = subparsers.add_parser('cnn', parents=[common], help='convolutional neural network')
    cnn.add_argument('--epochs', type=int, default=60)
    cnn.add_argument('--save-best', action='store_true',
                     help='save and restore the epoch with lowest dev RMSE using the chosen prediction rule')
    cnn.add_argument('--report-both', action='store_true',
                     help='after training, evaluate argmax and expected value; append two CSV rows')
    cnn.add_argument('--batch-size', type=int, default=32)
    cnn.add_argument('--lr', type=float, default=3e-3)
    cnn.add_argument('--weight-decay', type=float, default=5e-4)
    cnn.add_argument('--width', type=int, default=32, help='channels in the first conv layer')
    cnn.add_argument('--dropout', type=float, default=0.3)
    cnn.add_argument('--loss', choices=['ce', 'soft', 'soft-joint'], default='ce',
                     help='ce: cross-entropy with one-hot labels; '
                          'soft: cross-entropy with Gaussian soft labels; '
                          'soft-joint: soft plus lambda-reg times the MAE of the expected age')
    cnn.add_argument('--sigma', type=float, default=2.0,
                     help='std dev in years of the Gaussian soft labels (soft and soft-joint)')
    cnn.add_argument('--lambda-reg', type=float, default=1.0,
                     help='weight of the regression term (soft-joint)')
    cnn.add_argument('--checkpoint', default=None,
                     help='where to save the model (default: <out-dir>/cnn_<bins>_width-<width>_dropout-<dropout>[_<loss>_sigma-<sigma>].pt)')

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.bins is not None:
        suffix = 'bins[' + ','.join(f'{b:g}' for b in args.bins) + ']'
    elif args.num_bins is not None:
        suffix = f'{args.num_bins}-bins'
    else:
        suffix = 'all-ages'
    suffix += f'_max-age-{args.max_age}'
    if args.augment:
        suffix += '_augment'
    if args.ev:
        suffix += '_ev'
    results_csv = args.results_csv or os.path.join(args.out_dir, 'experiment_results.csv')
    if args.bins is not None:
        binning = 'custom:' + ','.join(f'{b:g}' for b in args.bins)
    elif args.num_bins is not None:
        binning = f'equal:{args.num_bins}'
    else:
        binning = 'all-ages'

    if args.model == 'softmax':
        save_path = args.save_path or os.path.join(args.out_dir, f'softmax_{suffix}_C-{args.C:g}.joblib')
        start = time.time()
        results = train_softmax(
            num_bins=args.num_bins, bins=args.bins, max_age=args.max_age, augment=args.augment,
            max_iter=args.max_iter, C=args.C, save_path=save_path, ev=args.ev,
            img_dir=args.img_dir
        )
        append_experiment_result(
            results_csv,
            {
                'model': 'softmax', 'binning': binning, 'max_age': args.max_age,
                'augment': args.augment, 'ev': args.ev, 'loss': 'ce',
                'max_iter': args.max_iter, 'C': args.C,
                'elapsed_hours': (time.time() - start) / 3600,
                'model_file': save_path,
            },
            results,
        )
    else:
        suffix += f'_width-{args.width}_dropout-{args.dropout:g}'
        if args.loss != 'ce':
            suffix += f'_{args.loss}_sigma-{args.sigma:g}'
        if args.loss == 'soft-joint':
            suffix += f'_lambda-{args.lambda_reg:g}'
        checkpoint = args.checkpoint or os.path.join(args.out_dir, f'cnn_{suffix}.pt')
        stem = os.path.splitext(checkpoint)[0]
        _, results, elapsed_hours = train_cnn(
            num_bins=args.num_bins, bins=args.bins, max_age=args.max_age, augment=args.augment,
            batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            width=args.width, dropout=args.dropout, checkpoint=checkpoint, rmse_csv=stem + '_rmse.csv',
            rmse_plot=stem + '_rmse.png', ev=args.ev, loss_type=args.loss,
            sigma=args.sigma, lambda_reg=args.lambda_reg, img_dir=args.img_dir,
            report_both=args.report_both, save_best=args.save_best
        )
        settings = {
                'model': 'cnn', 'binning': binning, 'max_age': args.max_age,
                'augment': args.augment, 'ev': args.ev, 'loss': args.loss,
                'sigma': args.sigma if args.loss != 'ce' else '',
                'lambda_reg': args.lambda_reg if args.loss == 'soft-joint' else '',
                'epochs': args.epochs, 'batch_size': args.batch_size,
                'lr': args.lr, 'weight_decay': args.weight_decay,
                'width': args.width, 'dropout': args.dropout,
                'elapsed_hours': elapsed_hours, 'model_file': checkpoint,
                'checkpoint_selection': 'best_dev_rmse' if args.save_best else 'final_epoch',
                'selected_epoch': results['selected_epoch'],
                'selection_prediction': 'expected_value' if args.ev else 'argmax',
        }
        if args.report_both:
            for use_ev, metrics in results['prediction_results'].items():
                append_experiment_result(results_csv, {**settings, 'ev': use_ev}, metrics)
        else:
            append_experiment_result(results_csv, settings, results)


if __name__ == '__main__':
    main()
