import { _electron, ElectronApplication, expect, Page, test } from '@playwright/test';

// Drives the real Electron shell. Set CORE_ELECTRON_EXE to test a packaged app.
test.describe('Electron shell', () => {
  let app: ElectronApplication;
  let page: Page;

  const opened = () => app.evaluate(() => (globalThis as any).opened.splice(0) as string[]);

  test.beforeAll(async () => {
    const { ELECTRON_IS_DEV: _dev, ELECTRON_RUN_AS_NODE: _node, ...env } = process.env;
    const exe = process.env['CORE_ELECTRON_EXE'];
    app = await _electron.launch({
      env: { ...env, NODE_ENV: 'test' } as Record<string, string>,
      ...(exe ? { executablePath: exe } : { args: ['.'] })
    });
    page = await app.firstWindow();
    await page.waitForURL('app://core/');
    await app.evaluate(({ shell }) => {
      (globalThis as any).opened = [];
      shell.openExternal = async (url: string) => { (globalThis as any).opened.push(url); };
    });
  });

  // Not app.close(): Electron can take over 15 s to shut down on a busy machine.
  test.afterAll(() => { app.process().kill(); });

  test.beforeEach(async () => {
    await page.goto('app://core/');
    await expect(page.locator('app-root')).not.toBeEmpty();
  });

  test('loads the app and its routes without Node access', async () => {
    expect(await page.evaluate(() => [origin, isSecureContext, typeof (window as any).require, typeof (window as any).process]))
      .toEqual(['app://core', true, 'undefined', 'undefined']);
    const prefs = await app.evaluate(({ BrowserWindow }) =>
      (BrowserWindow.getAllWindows()[0].webContents as any).getLastWebPreferences());
    expect(prefs).toMatchObject({ contextIsolation: true, sandbox: true, nodeIntegration: false, webSecurity: true });

    await page.goto('app://core/agents/marketplace');
    await expect(page.getByText(/marketplace/i).first()).toBeVisible();
    expect(new URL(page.url()).pathname).toBe('/agents/marketplace');
  });

  test('opens web links in the system browser and nothing else', async () => {
    await page.evaluate(() => {
      for (const url of ['https://example.com/a', 'file:///C:/Windows/win.ini', 'core-unknown-scheme:x', 'javascript:1', 'app://core/']) {
        window.open(url);
      }
    });
    await expect.poll(() => app.evaluate(() => (globalThis as any).opened.length)).toBe(1);
    expect(await opened()).toEqual(['https://example.com/a']);
    expect(app.windows()).toHaveLength(1);
  });

  test('cannot be navigated away from the app', async () => {
    for (const url of ['https://example.com/b', 'http://localhost:4200/', 'file:///C:/Windows/win.ini', 'data:text/html,x']) {
      await page.evaluate((target) => { location.href = target; }, url);
    }
    await expect.poll(() => app.evaluate(() => (globalThis as any).opened.length)).toBe(2);
    expect(await opened()).toEqual(['https://example.com/b', 'http://localhost:4200/']);

    const before = page.frames().length;
    await page.evaluate(() => {
      const frame = document.createElement('iframe');
      frame.src = 'https://example.com/c';
      document.body.append(frame);
    });
    await page.waitForTimeout(500);
    expect(page.frames().slice(before).map((f) => f.url()).filter((u) => u.includes('example.com'))).toEqual([]);
    expect(await opened()).toEqual([]);
    expect(page.url()).toBe('app://core/');
  });

  test('grants clipboard writes and denies other permissions', async () => {
    const states = await page.evaluate(async () => {
      const state = async (name: string) => (await navigator.permissions.query({ name: name as PermissionName })).state;
      return {
        write: await state('clipboard-write'),
        read: await state('clipboard-read'),
        location: await state('geolocation'),
        notify: await Notification.requestPermission(),
        camera: await navigator.mediaDevices.getUserMedia({ video: true }).then(() => 'granted', (e) => e.name)
      };
    });
    expect(states).toEqual({ write: 'granted', read: 'denied', location: 'denied', notify: 'denied', camera: 'NotAllowedError' });
  });
});
