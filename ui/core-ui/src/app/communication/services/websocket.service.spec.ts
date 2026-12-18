import { TestBed } from '@angular/core/testing';

import { WebSocketService } from './websocket.service';

describe('WebSocketService', () => {
  const original = globalThis.WebSocket;
  afterEach(() => { globalThis.WebSocket = original; localStorage.clear(); });

  it.each([['a~key??>', ['core', 'core.key.YX5rZXk_Pz4']], ['', ['core']]])(
    'sends the key %p as a subprotocol, not in the URL', (key, protocols) => {
      const socket = jest.fn(() => ({ close: jest.fn(), readyState: 0 }));
      globalThis.WebSocket = socket as never;
      localStorage.setItem('core_api_key', key);

      TestBed.inject(WebSocketService).connect('ui');

      expect(socket).toHaveBeenCalledWith('ws://localhost:8001/ws/ui', protocols);
    });
});
