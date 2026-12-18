console.log('Electron main process started');

const { app, BrowserWindow, net, protocol, session, shell } = require('electron');
const path = require('path');
const { pathToFileURL } = require('url');
const { APP_URL, DEV_URL, isAppUrl, isWebUrl, isPermissionAllowed, resolveAppFile } = require('./shell-policy');

let win;

// The packaged app must never load a page from the dev server.
const isDev = !app.isPackaged && (process.env.NODE_ENV === 'development' || process.env['ELECTRON_IS_DEV'] === '1');
const START_URL = isDev ? DEV_URL : APP_URL;

// The built app is served from app://core/ instead of file://: <base href="/">
// and Angular's router need a real origin with a root.
protocol.registerSchemesAsPrivileged([
  { scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true } }
]);

function serveApp() {
  const root = path.join(__dirname, 'dist', 'core-ui', 'browser');
  protocol.handle('app', (request) => {
    const file = resolveAppFile(request.url, root);
    return file ? net.fetch(pathToFileURL(file).toString()) : new Response(null, { status: 404 });
  });
}

function openInBrowser(url) {
  if (isWebUrl(url)) {
    shell.openExternal(url).catch((err) => console.error('Could not open link:', err));
  } else {
    console.warn('Blocked link with scheme', url.split(':', 1)[0]);
  }
}

// The window shows model output, so treat the page as untrusted: it stays on the
// app, opens no windows, and gets no permission it doesn't use. There is no
// preload script and no IPC; if you add some, check event.senderFrame's URL with
// isAppUrl() and validate every argument.
app.on('web-contents-created', (_event, contents) => {
  contents.setWindowOpenHandler(({ url }) => {
    openInBrowser(url);
    return { action: 'deny' };
  });
  contents.on('will-frame-navigate', (event) => {
    if (isAppUrl(event.url, START_URL)) { return; }
    event.preventDefault();
    if (event.isMainFrame) { openInBrowser(event.url); }
  });
  contents.on('will-redirect', (event) => {
    if (!isAppUrl(event.url, START_URL)) { event.preventDefault(); }
  });
  contents.on('will-attach-webview', (event) => event.preventDefault());
});

function restrictPermissions() {
  session.defaultSession.setPermissionRequestHandler((_contents, permission, callback, details) =>
    callback(isPermissionAllowed(permission, details.requestingUrl, START_URL)));
  session.defaultSession.setPermissionCheckHandler((_contents, permission, requestingOrigin) =>
    isPermissionAllowed(permission, requestingOrigin, START_URL));
}

function createWindow() {
  console.log('Creating browser window...');
  win = new BrowserWindow({
    width: 1920,
    height: 1080,
    webPreferences: {
      // The Angular renderer uses no Node APIs; keep it isolated so injected
      // script (e.g. via rendered LLM output) can't reach the OS.
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
    },
  });

  console.log('Loading', START_URL);
  win.loadURL(START_URL);

  // The following is optional and will open the DevTools:
  // win.webContents.openDevTools()

  win.on('closed', () => {
    win = null;
  });

  win.on('unresponsive', () => {
    console.error('Window is unresponsive!');
  });

  win.webContents.on('render-process-gone', (_event, details) => {
    console.error('Window has crashed!', details.reason);
  });
}

app.on('ready', () => {
  console.log('App is ready');
  serveApp();
  restrictPermissions();
  createWindow();
});

// on macOS, closing the window doesn't quit the app
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

// If your app has no windows, close the app when called
app.on('activate', () => {
  if (win === null) {
    createWindow();
  }
});

app.on('will-quit', () => {
  console.log('App will quit');
});

process.on('uncaughtException', (err) => {
  console.error('Uncaught Exception:', err);
});
