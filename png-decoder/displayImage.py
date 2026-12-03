import sys
import tkinter as tk

image = []

path = sys.argv[1] if len(sys.argv) > 1 else "output.txt"

with open(path, "r") as file:
    for line in file:
        pixels = line.strip().split()
        
        row = []
        for i in range(0, len(pixels), 3):
            r = int(pixels[i])
            g = int(pixels[i + 1])
            b = int(pixels[i + 2])
            row.append((r, g, b))

        image.append(row)



HEIGHT = len(image)
WIDTH = len(image[0])


root = tk.Tk()
canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT)
canvas.pack()

img = tk.PhotoImage(width=WIDTH, height=HEIGHT)

rows = []
for y in range(HEIGHT):
    row = []
    for x in range(WIDTH):
        r, g, b = image[y][x]
        row.append(f'#{r:02x}{g:02x}{b:02x}')
    rows.append('{' + ' '.join(row) + '}')

img.put(' '.join(rows))
canvas.create_image(0, 0, anchor='nw', image=img)

root.mainloop()