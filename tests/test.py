import os
import sys

path = "../data"

total = 0
cnt = 0
for filename in os.listdir(path):
    for filevideo in os.listdir(os.path.join(path, filename)):
        if filevideo.endswith(".mp4"):
            cnt += 1
    total += cnt
    print(filename, cnt, sep=" ")
    cnt = 0
print(total)