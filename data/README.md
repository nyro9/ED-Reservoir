# Dataset

This project uses **CIFAR10-DVS** (Li et al., 2017): 10,000 event-camera recordings of images from the CIFAR-10 dataset, with 1,000 recordings for each of 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). The recordings were made by moving each image on a monitor in front of an event camera. Each recording lasts about 1.3 s.

The dataset is not included in this repository because of its size (about 11 GB).

## Download

The dataset is available from figshare: [CIFAR10-DVS](https://figshare.com/articles/dataset/CIFAR10-DVS_New/4724671). It consists of one zip file per class (`airplane.zip` to `truck.zip`, about 1 GB each). The zip files do not need to be extracted.

Reference: H. Li, H. Liu, X. Ji, G. Li and L. Shi, "CIFAR10-DVS: An event-stream dataset for object classification," *Frontiers in Neuroscience*, vol. 11, 309, 2017.

## Using the data

Place the zip files in one folder and pass that folder to the scripts with `--data`:

| `--data` points to | Example |
|---|---|
| a folder of class zips | `--data /path/to/CIFAR10-DVS` |
| a single class zip | `--data /path/to/CIFAR10-DVS/airplane.zip` |
| extracted class folders | `--data data/CIFAR10-DVS`, containing `airplane/*.aedat4`, … |

Both the `.aedat4` format and the older `.aedat` format are supported. Afterglow finds the zips automatically if the project folder is placed next to them.

This `data/` folder can hold local copies of the dataset; its contents are excluded from version control by `.gitignore`.
