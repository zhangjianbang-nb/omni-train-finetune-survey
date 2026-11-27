const puppeteer = require('/home/whu/workspace/servers/chatgpt-browser/node_modules/puppeteer-core');
const path = require('path');

(async () => {
  const browser = await puppeteer.launch({
    executablePath: '/snap/bin/chromium',
    headless: 'new',
    pipe: true,
    args: ['--no-sandbox', '--disable-gpu'],
  });
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(__dirname, 'index.html'), { waitUntil: 'load' });
  await new Promise(r => setTimeout(r, 600));
  await page.pdf({
    path: 'report.pdf',
    preferCSSPageSize: true,
    printBackground: true,
    displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate:
      '<div style="width:100%;font-size:7.5pt;color:#8a8175;text-align:center;font-family:sans-serif;">' +
      'Omni 模型训练与微调方法调研 · <span class="pageNumber"></span> / <span class="totalPages"></span></div>',
  });
  console.log('pdf written');
  await browser.close();
})();
