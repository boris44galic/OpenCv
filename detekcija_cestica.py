import os
import sys

import cv2
import numpy as np


SIGMA = 1.5          # Gausovo zamucenje crvenog kanala
ADAPT_BLOK = 101     # velicina bloka za adaptivni prag
ADAPT_C = 20         # konstanta C za adaptivni prag
MAX_RUPA = 3000      # rupe manje od ovoga (u pikselima) se popunjavaju
H = 8                # minimalna dubina suzenja da bi se cestice razdvojile u pixelima
MIN_POVRSINA = 100   # manje cestice se odbacuju

PRIKAZ = False       # True -> prikazi medjukorake sa cv2.imshow

KERNEL3 = np.ones((3, 3), np.uint8)


def napravi_masku(img):

    r = img[:, :, 2]                     # crveni kanal: bakar je svijetao, izolacija tamna
    r_blur = cv2.GaussianBlur(r, (0, 0), SIGMA)

    _, bin_img = cv2.threshold(r_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    adapt = cv2.adaptiveThreshold(r_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, ADAPT_BLOK, ADAPT_C)
    maska = cv2.bitwise_and(bin_img, adapt)

    maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # popunjavanje malih rupa (tamne mrlje unutar cestice)
    n, labele, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(maska), connectivity=4)
    male = stats[:, cv2.CC_STAT_AREA] < MAX_RUPA
    male[0] = False                      # labela 0 su pikseli same maske
    maska[male[labele]] = 255
    return maska


def h_maksimumi(dist, h):

    rek = np.maximum(dist - h, 0)
    while True:
        nova = np.minimum(cv2.dilate(rek, KERNEL3), dist)
        if np.array_equal(nova, rek):
            break
        rek = nova
    return (dist - rek) >= h - 1e-3


def poplavi(dist, markeri, maska):
    labele = markeri.astype(np.float32)
    nivo = float(dist.max())
    while nivo > -1:
        slobodni = maska & (labele == 0) & (dist >= nivo)
        while True:
            rast = cv2.dilate(labele, KERNEL3)
            novi = slobodni & (rast > 0)
            if not novi.any():
                break
            labele[novi] = rast[novi]
            slobodni = slobodni & ~novi
        nivo -= 1
    return labele.astype(np.int32)


def razdvoji(komponenta):
    dist = cv2.distanceTransform(komponenta, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), 1)
    dist[komponenta == 0] = 0

    vrhovi = h_maksimumi(dist, H) & (komponenta > 0)
    n, markeri = cv2.connectedComponents(vrhovi.astype(np.uint8), connectivity=8)
    if n <= 2:                           # samo jedan marker -> jedna cestica
        return (komponenta > 0).astype(np.int32)
    return poplavi(dist, markeri, komponenta > 0)


def obradi_sliku(img):
    maska = napravi_masku(img)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(maska, connectivity=8)

    redovi = []
    for i in range(1, n):
        x, y, w, h, povrsina = stats[i]
        if povrsina < MIN_POVRSINA:
            continue

        komponenta = (cc[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        komponenta = cv2.copyMakeBorder(komponenta, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)

        if povrsina < 4 * MIN_POVRSINA:  # male komponente se ne razdvajaju
            labele = (komponenta > 0).astype(np.int32)
        else:
            labele = razdvoji(komponenta)

        for k in range(1, labele.max() + 1):
            cestica = (labele == k).astype(np.uint8)
            a = cv2.countNonZero(cestica)
            if a < MIN_POVRSINA:
                continue
            konture = cv2.findContours(cestica, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
            (cx, cy), (d1, d2), ugao = cv2.minAreaRect(np.vstack(konture))
            if d1 < d2:                  # ugao se racuna za duzu stranu
                d1, d2 = d2, d1
                ugao += 90
            redovi.append([cx + x - 1, cy + y - 1, a, d1, d2, ugao % 180])

    if PRIKAZ:
        prikazi(img, maska, redovi)
    return redovi


def prikazi(img, maska, redovi):
    vis = img.copy()
    for cx, cy, a, d1, d2, ugao in redovi:
        tacke = cv2.boxPoints(((cx, cy), (d1, d2), ugao))
        cv2.polylines(vis, [np.int32(np.round(tacke))], True, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imshow('maska', cv2.resize(maska, None, fx=0.4, fy=0.4))
    cv2.imshow('cestice', cv2.resize(vis, None, fx=0.4, fy=0.4))
    cv2.waitKey(0)


def sacuvaj_csv(putanja, redovi):
    with open(putanja, 'w', newline='', encoding='utf-8') as f:
        f.write('centroid_x,centroid_y,area_px,major_axis_px,minor_axis_px,orientation_deg\n')
        for cx, cy, a, d1, d2, ugao in redovi:
            f.write(f'{cx:.2f},{cy:.2f},{a},{d1:.2f},{d2:.2f},{ugao:.2f}\n')


if __name__ == '__main__':
    ulaz = sys.argv[1] if len(sys.argv) > 1 else 'images'
    izlaz = sys.argv[2] if len(sys.argv) > 2 else 'predictions'
    os.makedirs(izlaz, exist_ok=True)

    for ime in sorted(os.listdir(ulaz)):
        if not ime.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
            continue
        img = cv2.imread(os.path.join(ulaz, ime))
        redovi = obradi_sliku(img)
        sacuvaj_csv(os.path.join(izlaz, os.path.splitext(ime)[0] + '.csv'), redovi)
        print(f'{ime}: {len(redovi)} cestica')
