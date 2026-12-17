# Detekcija feromagnetnih čestica na mikroskopskim slikama

Rješenje OpenCV domaćeg zadatka. Za svaku ulaznu sliku program pronalazi pojedinačne
bakarne čestice i za svaku upisuje jedan red u CSV fajl (centar, površina, duža i kraća
strana orijentisanog pravougaonika i ugao duže strane).

## Potrebno

- Python 3
- OpenCV i NumPy:

```
pip install -r requirements.txt
```

## Pokretanje

Iz ovog foldera:

```
python detekcija_cestica.py images predictions
```

Prvi argument je folder sa ulaznim slikama, a drugi folder u koji se upisuju CSV fajlovi. Obrada svih 6 slika traje oko pola minuta.

Provjera rezultata:

```
python grade.py gt predictions
```

Ako se u `detekcija_cestica.py` postavi `PRIKAZ = True`, za svaku sliku se prikazuju
binarna maska i detektovane čestice (`cv2.imshow`).

**mean_f1 = 0.6727**

Izlazni CSV fajlovi nalaze se u folderu `predictions/`.
