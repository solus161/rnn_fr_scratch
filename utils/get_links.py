import scrapy

OUTPUT_FILE = 'data/links.txt'

class Spider(scrapy.Spider):
    """
    Get all the link to stories
    """
    name = 'spider'
    start_urls = ['https://sherlock-holm.es/stories/html/']

    def parse(self, response, **kwargs):
        # Get tr
        trs = response.xpath('//tr')

        tds = []
        for tr in trs:
            tds.extend(tr.xpath('//td'))

        links = []
        for td in tds:
            texts = td.xpath('//a')
            for t in texts:
                link = t.attrib['href']
                if link[-4:] == 'html' and link not in links:
                    print(link)
                    links.append(link)

        with open(OUTPUT_FILE, 'w') as f:
            f.write('\n'.join(links))