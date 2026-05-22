# forest_python

Tady jsi v branchi youden

musis mit 
data/TEVA
data/TRVA

a musis mit zscore a zscore_parameters
z projektu
https://github.com/chazzka/depth_estimation

## Setup (venv)
```
cd forest_python
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## Tests
```
cd forest_python
pytest
```

## Examples
German dataset example:
```
cd forest_python
python -m forest_python.example.run_german
```

Simple synthetic example:
```
cd forest_python
python -m forest_python.example.run_simple
```
