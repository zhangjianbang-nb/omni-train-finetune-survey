const puppeteer = require('/home/whu/workspace/servers/chatgpt-browser/node_modules/puppeteer-core');
const path = require('path');

const FILE = 'file://' + path.resolve(__dirname, 'index.html');

(async () => {
  const browser = await puppeteer.launch({
    executablePath: '/snap/bin/chromium',
    headless: 'new',
    pipe: true,
    args: ['--no-sandbox', '--disable-gpu', '--hide-scrollbars', '--font-render-hinting=none'],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
  await page.goto(FILE, { waitUntil: 'load' });
  await new Promise(r => setTimeout(r, 800));

  // 1. hero / top
  await page.screenshot({ path: 'shots/01-top.png' });

  // 2. chapter 5.3.1 code block
  const anchor = await page.evaluate(() => {
    const h = [...document.querySelectorAll('h4')].find(x => x.textContent.includes('5.3.1'));
    if (!h) return null;
    const r = h.getBoundingClientRect();
    return r.top + window.scrollY;
  });
  if (anchor !== null) {
    await page.evaluate(y => window.scrollTo(0, y - 20), anchor);
    await new Promise(r => setTimeout(r, 400));
    await page.screenshot({ path: 'shots/02-code.png' });
  }

  // 3. chapter 7 table
  const t = await page.evaluate(() => {
    const h = [...document.querySelectorAll('h2')].find(x => x.textContent.includes('第七章'));
    if (!h) return null;
    const r = h.getBoundingClientRect();
    return r.top + window.scrollY;
  });
  if (t !== null) {
    await page.evaluate(y => window.scrollTo(0, y - 20), t);
    await new Promise(r => setTimeout(r, 400));
    await page.screenshot({ path: 'shots/03-table.png' });
  }

  // 4. mobile top
  await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await new Promise(r => setTimeout(r, 500));
  await page.screenshot({ path: 'shots/04-mobile.png' });

  // metrics
  const info = await page.evaluate(() => ({
    scrollH: document.documentElement.scrollHeight,
    overflowX: document.documentElement.scrollWidth > window.innerWidth,
    wideTables: [...document.querySelectorAll('.table-wrap')].filter(w => w.scrollWidth > w.clientWidth).length,
  }));
  console.log(JSON.stringify(info));
  await browser.close();
})();
