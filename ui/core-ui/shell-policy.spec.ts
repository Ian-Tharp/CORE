import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const { resolveAppFile } = require('./shell-policy');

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
