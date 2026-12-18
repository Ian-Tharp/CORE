// Decisions made by the Electron shell, kept free of Electron so Jest can test them.
const fs = require('fs');
const path = require('path');

const APP_URL = 'app://core/';
const DEV_URL = 'http://localhost:4200/';

function parse(url) {
  try { return new URL(url); } catch { return null; }
}

/** True if url belongs to the app served at startUrl (APP_URL or DEV_URL). */
function isAppUrl(url, startUrl) {
  const a = parse(url);
  const b = parse(startUrl);
  // Compare protocol and host: URL.origin is "null" for custom schemes.
  return !!a && !!b && a.protocol === b.protocol && a.host === b.host;
}

/** True for links that may be handed to the system browser. */
function isWebUrl(url) {
  return ['http:', 'https:'].includes(parse(url)?.protocol);
}

/** The app copies text to the clipboard and needs no other permission. */
function isPermissionAllowed(permission, requestingUrl, startUrl) {
  return permission === 'clipboard-sanitized-write' && isAppUrl(requestingUrl, startUrl);
}

/** File to serve for an app:// URL, or null. Extensionless paths are Angular routes. */
function resolveAppFile(requestUrl, root) {
  if (!isAppUrl(requestUrl, APP_URL)) { return null; }
  let pathname;
  try { pathname = decodeURIComponent(new URL(requestUrl).pathname); } catch { return null; }

  const file = path.resolve(root, `.${pathname}`);
  const relative = path.relative(root, file);
  if (relative.split(path.sep)[0] === '..' || path.isAbsolute(relative)) { return null; }
  if (fs.statSync(file, { throwIfNoEntry: false })?.isFile()) { return file; }
  return path.extname(file) ? null : path.join(root, 'index.html');
}

module.exports = { APP_URL, DEV_URL, isAppUrl, isWebUrl, isPermissionAllowed, resolveAppFile };
