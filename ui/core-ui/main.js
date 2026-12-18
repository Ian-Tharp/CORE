console.log('Electron main process started');

const { app, BrowserWindow, net, protocol } = require('electron');
const path = require('path');
const { pathToFileURL } = require('url');
const { APP_URL, resolveAppFile } = require('./shell-policy');

let win;

// The packaged app must never load a page from the dev server.
const isDev = !app.isPackaged && (process.env.NODE_ENV === 'development' || process.env['ELECTRON_IS_DEV'] === '1');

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

  const startUrl = isDev ? 'http://localhost:4200/' : APP_URL;
  console.log('Loading', startUrl);
  win.loadURL(startUrl);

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
