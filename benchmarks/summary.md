# causallens measurements

{'seed': 42, 'device': 'CPU', 'peak_vram_mb': None, 'python': '3.12.16', 'os': 'Windows', 'threads': 20, 'ram_gb': 16.87, 'cpu': 'Intel64 Family 6 Model 154 Stepping 3, GenuineIntel', 'runtime_s': 4.537592399981804, 'peak_ram_mb': 212.7872, 'versions': {'numpy': '2.5.5', 'psutil': '7.2.2', 'matplotlib': '3.11.2', 'causallens': '1.0.0'}}

name|p50_ms|ate|bias|rmse|coverage
---|---|---|---|---|---
naive strength 0.5|0.0551|2.3146|0.31461|0.35485|
regression strength 0.5|2.799|2.0068|0.0067703|0.095581|
matching strength 0.5|3.8336|1.9752|-0.024812|0.11906|
IPW strength 0.5|6.2823|2.0137|0.01371|0.092301|
AIPW strength 0.5|21.354|2.0094|0.0094497|0.094494|0.9
S strength 0.5|8.0826|2.0006|0.0005784|0.09439|
T strength 0.5|12.508|2.008|0.0080261|0.096105|
X strength 0.5|37.572|2.008|0.0080261|0.096105|
naive strength 2.5|0.0587|2.8987|0.8987|0.90953|
regression strength 2.5|2.8788|1.9629|-0.037108|0.1188|
matching strength 2.5|4.7438|2.0553|0.055299|0.38179|
IPW strength 2.5|8.1353|2.1948|0.19484|0.25781|
AIPW strength 2.5|23.787|1.9623|-0.037741|0.13811|1
S strength 2.5|7.8245|1.9629|-0.037121|0.12133|
T strength 2.5|12.644|1.9625|-0.037511|0.11931|
X strength 2.5|39.213|1.9625|-0.037511|0.11931|
Feed trial naive||163.38|||
Feed trial regression||163.38|||
Feed trial matching||173.32|||
Feed trial IPW||163.38|||
Feed trial AIPW||161.75|||
Feed trial S||164.11|||
Feed trial T||164.11|||
Feed trial X||164.11|||

See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.
