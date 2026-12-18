import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { lastValueFrom, toArray } from 'rxjs';
import { TextDecoder, TextEncoder } from 'util';

import { EngineService } from './engine.service';

describe('EngineService streaming', () => {
  let service: EngineService;
  let fetchMock: jest.Mock;
  const original = { fetch: globalThis.fetch, decoder: globalThis.TextDecoder };

  beforeEach(() => {
    localStorage.setItem('core_api_key', 'my-key');
    fetchMock = jest.fn();
    Object.assign(globalThis, { fetch: fetchMock, TextDecoder });
    TestBed.configureTestingModule({ providers: [provideHttpClient()] });
    service = TestBed.inject(EngineService);
  });
  afterEach(() => {
    localStorage.clear();
    Object.assign(globalThis, { fetch: original.fetch, TextDecoder: original.decoder });
  });

  /** A response body that arrives in `size`-byte reads. */
  function respond(text: string, size: number) {
    const bytes = new TextEncoder().encode(text);
    let at = 0;
    const read = async () => {
      if (at >= bytes.length) { return { done: true, value: undefined }; }
      const value = bytes.slice(at, at += size);
      return { done: false, value };
    };
    fetchMock.mockResolvedValue({ ok: true, body: { getReader: () => ({ read }) } });
  }

  it.each([1, 7, 10_000])('keeps events that arrive in %i-byte reads', async (size) => {
    const events = [{ event: 'start', run_id: 'é✋' }, { event: 'complete', response: 'x'.repeat(50) }];
    respond(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(''), size);
    expect(await lastValueFrom(service.streamCoreExecution('r', 'hi').pipe(toArray()))).toEqual(events);
  });

  it('approves with the action ids and nothing else', async () => {
    respond('data: {"event":"complete"}\n\n', 100);
    await lastValueFrom(service.approveHeldSteps('run-1', ['digest-1']));
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toMatch(/\/engine\/runs\/run-1\/approve$/);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ approved_actions: ['digest-1'] });
    expect(init.headers['X-API-Key']).toBe('my-key');
  });

  it('reports why the server refused', async () => {
    fetchMock.mockResolvedValue({
      ok: false, status: 409, statusText: 'Conflict', json: async () => ({ detail: 'Already used.' })
    });
    await expect(lastValueFrom(service.approveHeldSteps('r', ['d']))).rejects.toThrow('HTTP 409: Already used.');
  });

  it('aborts the request when unsubscribed', () => {
    fetchMock.mockReturnValue(new Promise(() => undefined));
    service.streamCoreExecution('r', 'hi').subscribe().unsubscribe();
    expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
  });
});
