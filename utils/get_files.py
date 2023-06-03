import scrapy
import os

FILE_LINKS = 'data/links.txt'
OUTPUT_FOLDER = 'data'
LINK_PREFIX = 'https://sherlock-holm.es/stories/html/'

with open(FILE_LINKS, 'r') as f:
    links = f.read().split('\n')
    links = [LINK_PREFIX + i for i in links]

class Spider(scrapy.Spider):
    name = 'spider'
    start_urls = links

    def parse(self, response, **kwargs):
        # Get title
        div_title = response.xpath('//body/div[@class="title-display"]')
        title = div_title.xpath('.//h1/text()').get()

        print(f'Crawling {title}')
        title = '_'.join(title.lower().split(' '))
        
        # Get texts
        texts = []
        paragraphs = response.xpath('//p')
        for p in paragraphs:
            text = ' '.join(p.xpath('.//text()').getall())
            texts.append(text)
        
        with open(os.path.join(OUTPUT_FOLDER, 'story_' + title + '.txt'), 'w') as f:
            f.write('\n'.join(texts))

        print(f'Done crawling {title}')