# ncmdump_py

Converts .ncm files into mp3 or flac and restores basic tags and cover art.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Show help:

```bash
python -m ncmdump_py -h
```

Show version:

```bash
python -m ncmdump_py -v
```

Convert files:

```bash
python -m ncmdump_py song1.ncm song2.ncm
```

Convert all .ncm files in a directory:

```bash
python -m ncmdump_py -d source_dir
```

Recursive convert and keep directory structure:

```bash
python -m ncmdump_py -d source_dir -r -o output_dir
```

Remove source files after successful conversion:

```bash
python -m ncmdump_py -m song1.ncm
```
