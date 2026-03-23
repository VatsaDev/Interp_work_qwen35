import random

out_path = "add.txt"

for i in range(1000):

    a = random.randint(0, 100)
    b = random.randint(0, 100)

    with open(out_path, 'a') as f:
        f.write(f"{a}+{b}={a+b}\n")

print("written")


