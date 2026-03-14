import urllib.request
import os

images = {
    "musk1.jpg": "https://upload.wikimedia.org/wikipedia/commons/e/ed/Elon_Musk_Royal_Society.jpg",
    "musk2.jpg": "https://upload.wikimedia.org/wikipedia/commons/c/cb/Elon_Musk_in_2015.jpg",
    "gates.jpg": "https://upload.wikimedia.org/wikipedia/commons/a/a0/Bill_Gates_2018.jpg"
}

for name, url in images.items():
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req) as response, open(name, 'wb') as out_file:
            out_file.write(response.read())
        print(f"Downloaded {name}")
    except Exception as e:
        print(f"Failed {name}: {e}")
