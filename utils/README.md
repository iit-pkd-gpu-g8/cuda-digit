# Utilities

## Fetch
`fetch.py` fetches the MNIST dataset into the path specified.
This attempts to create directories as required to validate the path.

### Prerequisites
* Python
* Torchvision

### Usage
```bash
python fetch.py <path>
```

This path represents the `<dataset-root-directory>` arguement for the CNN executable

> [!WARNING]
> This fetches the dataset in raw IDX format

