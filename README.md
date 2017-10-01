# Challenge: N+1 fish, N+2 fish
Code and report related to the competition N+1 fish, N+2 fish hosted by Drivendata: https://www.drivendata.org/competitions/48/identify-fish-challenge/

## Setup
Make sure you have access to a NVIDIA GPU (support for CUDA 8 is recommened). Make sure you have already install CUDA, CUDNN.

You can install the environment using [Miniconda](https://conda.io/miniconda.html):

```
conda env create -f environment.yml python=3.5
```


## Launch Jupyter
```
source activate fish
jupyter notebook --notebook-dir=notebooks --ip <your_LAN_ip> --port 8888
```
The `--ip` and `--port` arguments are optional if you are planning to launch this notebook on your local computer and access it from another local computer
