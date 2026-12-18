import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const { APP_URL, DEV_URL, isAppUrl, isPermissionAllowed, isWebUrl, resolveAppFile } = require('./shell-policy');

describe('resolveAppFile', () => {
  let base: string;
  let root: string;

  beforeAll(() => {
    base = mkdtempSync(join(tmpdir(), 'core-shell-'));
    root = join(base, 'browser');
    mkdirSync(root);
    writeFileSync(join(root, 'index.html'), '');
    writeFileSync(join(root, 'main.js'), '');
    writeFileSync(join(base, 'secret.txt'), '');
  });

  afterAll(() => rmSync(base, { recursive: true }));

  it('serves files, and index.html for Angular routes', () => {
    expect(resolveAppFile('app://core/main.js?v=1', root)).toBe(join(root, 'main.js'));
    expect(resolveAppFile('app://core/', root)).toBe(join(root, 'index.html'));
    expect(resolveAppFile('app://core/agents/library', root)).toBe(join(root, 'index.html'));
  });

  it('does not answer a missing asset with the index page', () => {
    expect(resolveAppFile('app://core/missing.js', root)).toBeNull();
  });

  it.each([
    'app://core/%2e%2e%2fsecret.txt',
    'app://core/..%2fsecret.txt',
    'app://core/..%5csecret.txt',
    'app://core/%5c..%5c..%5csecret.txt',
    'app://core/%',
    'app://other/main.js',
    'file:///main.js'
  ])('refuses %s', (url) => {
    expect(resolveAppFile(url, root)).toBeNull();
  });
});

describe('link and permission policy', () => {
  it('recognises only the app itself', () => {
    expect(isAppUrl('app://core/agents?x=1', APP_URL)).toBe(true);
    expect(isAppUrl('http://localhost:4200/agents', DEV_URL)).toBe(true);
    for (const url of ['app://core.evil/', 'app://other/', 'file:///C:/x', 'null', '']) {
      expect(isAppUrl(url, APP_URL)).toBe(false);
    }
    for (const url of ['http://localhost:4201/', 'https://localhost:4200/', 'http://localhost:4200@evil.com/']) {
      expect(isAppUrl(url, DEV_URL)).toBe(false);
    }
  });

  it('sends only http and https links to the system browser', () => {
    expect(isWebUrl('https://example.com/')).toBe(true);
    expect(isWebUrl('HTTP://example.com/')).toBe(true);
    for (const url of ['file:///C:/x.exe', 'ms-settings:', 'javascript:alert(1)', 'mailto:a@b.c', 'app://core/', '//x', '']) {
      expect(isWebUrl(url)).toBe(false);
    }
  });

  it('allows the app to write to the clipboard and nothing else', () => {
    expect(isPermissionAllowed('clipboard-sanitized-write', APP_URL, APP_URL)).toBe(true);
    expect(isPermissionAllowed('clipboard-sanitized-write', 'https://example.com/', APP_URL)).toBe(false);
    for (const permission of ['clipboard-read', 'media', 'geolocation', 'notifications', 'openExternal', 'hid']) {
      expect(isPermissionAllowed(permission, APP_URL, APP_URL)).toBe(false);
    }
  });
});
