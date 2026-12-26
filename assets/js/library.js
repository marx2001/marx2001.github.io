const libraryQuery = document.getElementById('library-query');
const rows = [...document.querySelectorAll('.source-row')];
const statusLine = document.querySelector('.library-message');
libraryQuery.addEventListener('input', () => {
  const query = libraryQuery.value.trim().toLowerCase();
  let count = 0;
  for (const row of rows) {
    row.hidden = !row.firstElementChild.textContent.toLowerCase().includes(query);
    if (!row.hidden) count++;
  }
  document.querySelectorAll('.script-group').forEach(group => {
    group.hidden = !group.querySelector('.source-row:not([hidden])');
  });
  statusLine.textContent = query ? '找到 ' + count + ' 份脚本' : '';
});
for (const row of rows) {
  const button = row.querySelector('button');
  button.addEventListener('click', async () => {
    try {
      const response = await fetch(row.querySelector('.source-name').href);
      if (!response.ok) throw new Error('File unavailable');
      await navigator.clipboard.writeText(await response.text());
      button.textContent = '已复制';
    } catch {
      button.textContent = '请打开源码复制';
    }
    setTimeout(() => { button.textContent = '复制'; }, 2500);
  });
}
