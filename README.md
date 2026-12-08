# Dataset
We used the UTKFace dataset from Kaggle: https://www.kaggle.com/datasets/jangedoo/utkface-new.

# Some commands used to generate results:

### Baseline softmax regression
`python csci_467_project.py softmax`

### Baseline CNN
`python csci_467_project.py cnn`

### Classification with equal-width age bins
`python csci_467_project.py cnn --num-bins 7`

### Classification with human development bins
`python csci_467_project.py cnn --bins 0 2 5 13 20 35 50 65 85`

### Training with data augmentation
`python csci_467_project.py cnn --augment`

### Prediction using expected value instead of argmax
`python csci_467_project.py cnn --ev`

### Training with Gaussian soft labels (DLDL)
`python csci_467_project.py cnn --loss soft --sigma 2.0`

### Training with joint classification and regression loss
`python csci_467_project.py cnn --loss soft-joint --sigma 2.0 --lambda-reg 1.0`

### CNN hyperparameter tuning
`python csci_467_project.py cnn --lr 0.003 --width 32 --dropout 0.3 --weight-decay 0.0005 --batch-size 32 --epochs 60`
