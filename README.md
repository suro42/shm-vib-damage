# SHM — Vibration-Based Damage Detection
End-to-end supervised ML baseline for vibration SHM.

## Quick start N°1
```powershell
.\.venv\Scripts\activate
python src\shmml\train.py --config configs\default.yaml
python src\shmml\evaluate.py --config configs\default.yaml
```
## Quick start N°2
```powershell
make setup # 
make toy # generate toy signals
make train
make eval
```
