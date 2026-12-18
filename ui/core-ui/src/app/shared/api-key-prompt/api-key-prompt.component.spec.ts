import { HttpClient, provideHttpClient, withInterceptors } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { coreApiKeyInterceptor } from '../../interceptors/core-api-key.interceptor';
import { ApiKeyPromptComponent } from './api-key-prompt.component';

describe('ApiKeyPromptComponent', () => {
  const url = 'http://localhost:8001/agents';
  const showModal = jest.fn();

  beforeEach(() => {
    localStorage.clear();
    showModal.mockClear();
    // jsdom has <dialog> but not showModal().
    HTMLDialogElement.prototype.showModal = showModal;
    TestBed.configureTestingModule({
      imports: [ApiKeyPromptComponent],
      providers: [provideHttpClient(withInterceptors([coreApiKeyInterceptor])), provideHttpClientTesting()]
    });
  });
  afterEach(() => localStorage.clear());

  function answer(requestUrl: string, status: number) {
    TestBed.inject(HttpClient).get(requestUrl).subscribe({ error: () => undefined });
    TestBed.inject(HttpTestingController).expectOne(requestUrl).flush({}, { status, statusText: 'x' });
  }

  it('opens only when the backend refuses the key', () => {
    const fixture = TestBed.createComponent(ApiKeyPromptComponent);
    answer(url, 403);
    answer('https://example.com/x', 401);
    fixture.detectChanges();
    expect(showModal).not.toHaveBeenCalled();

    answer(url, 401);
    fixture.detectChanges();
    expect(showModal).toHaveBeenCalledTimes(1);
  });

  it('remembers the entered key and starts over', () => {
    const fixture = TestBed.createComponent(ApiKeyPromptComponent);
    const reload = jest.spyOn(fixture.componentInstance as never, 'reload').mockImplementation();
    fixture.detectChanges();
    const root = fixture.nativeElement as HTMLElement;
    root.querySelector('input')!.value = ' my-key\n';
    root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));

    expect(reload).toHaveBeenCalledTimes(1);
    TestBed.inject(HttpClient).get(url).subscribe();
    const request = TestBed.inject(HttpTestingController).expectOne(url).request;
    expect(request.headers.get('X-API-Key')).toBe('my-key');
  });
});
