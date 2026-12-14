import sys
sys.stdout.reconfigure(encoding='utf-8')
from bs4 import BeautifulSoup
soup = BeautifulSoup(open('data/page_sample.html',encoding='utf-8').read(),'html.parser')
links = [l for l in soup.find_all('a', href=True) if '/item/' in l['href']]
print('nb liens item:', len(links))
l = links[0]
node = l
for i in range(10):
    node = node.parent
    if node is None:
        print('fin')
        break
    cls = node.get('class')
    txt = node.get_text(' ', strip=True)
    print('=== niveau', i, 'tag=', node.name, 'classes=', cls, '===')
    print(txt[:400])
    print()