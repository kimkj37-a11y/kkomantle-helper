import gzip, urllib.request, array, math, json, os, sys
url="https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ko.300.vec.gz"
os.makedirs("data",exist_ok=True)
words=[]; vectors=array.array("f")
with urllib.request.urlopen(url,timeout=120) as src, gzip.GzipFile(fileobj=src) as f:
    header=f.readline().split()
    if int(header[1])!=300: raise ValueError("Unexpected dimension")
    for line in f:
        fields=line.decode("utf-8",errors="replace").split()
        if len(fields)!=301: continue
        w=fields[0]
        if not all("가"<=ch<="힣" for ch in w) or len(w)>12: continue
        v=list(map(float,fields[1:])); norm=math.sqrt(sum(x*x for x in v))
        if not norm: continue
        words.append(w); vectors.extend(x/norm for x in v)
        if len(words)>=65000: break
if len(words)<10000: raise ValueError("Too few words")
if sys.byteorder!="little": vectors.byteswap()
with open("data/words.json","w",encoding="utf-8") as f: json.dump(words,f,ensure_ascii=False)
with open("data/vectors.bin","wb") as f: vectors.tofile(f)
with open("data/meta.json","w") as f: json.dump({"count":len(words),"dimensions":300,"source":url,"format":"float32-le","license":"CC BY-SA 3.0"},f)
print("Built",len(words),"vectors")
