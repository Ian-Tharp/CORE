// Decisions made by the Electron shell, kept free of Electron so Jest can test them.
const fs = require('fs');
const path = require('path');

const APP_URL = 'app://core/';

/** File to serve for an app:// URL, or null. Extensionless paths are Angular routes. */
function resolveAppFile(requestUrl, root) {
  let pathname;
  try {
    const url = new URL(requestUrl);
    if (url.protocol !== 'app:' || url.host !== 'core') { return null; }
    pathname = decodeURIComponent(url.pathname);
  } catch {
    return null;
  }

  const file = path.resolve(root, `.${pathname}`);
  const relative = path.relative(root, file);
  if (relative.split(path.sep)[0] === '..' || path.isAbsolute(relative)) { return null; }
  if (fs.statSync(file, { throwIfNoEntry: false })?.isFile()) { return file; }
  return path.extname(file) ? null : path.join(root, 'index.html');
}

module.exports = { APP_URL, resolveAppFile };
