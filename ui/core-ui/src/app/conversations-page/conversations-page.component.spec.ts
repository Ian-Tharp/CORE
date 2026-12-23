import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideNoopAnimations } from '@angular/platform-browser/animations';

import { ConversationsPageComponent } from './conversations-page.component';

describe('ConversationsPageComponent', () => {
  let component: ConversationsPageComponent;
  let fixture: ComponentFixture<ConversationsPageComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ConversationsPageComponent],
      // ConversationsPageComponent injects ConversationsService (HttpClient-based)
      // and renders child standalone components (ChatWindowComponent,
      // EnginePlaygroundComponent) whose root-provided services also depend on
      // HttpClient. The animations on the child chat window require an animations
      // provider. All of these are satisfied with the standard standalone testing
      // providers below.
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        provideNoopAnimations()
      ]
    }).compileComponents();

    fixture = TestBed.createComponent(ConversationsPageComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('keeps chat and playground in the two-column conversations layout', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.two-col')).toBeTruthy();
    expect(compiled.querySelector('app-chat-window')).toBeTruthy();
    expect(compiled.querySelector('app-engine-playground')).toBeTruthy();
  });

  it('keeps prior conversations and shows an honest sentence when the list fails', () => {
    const http = TestBed.inject(HttpTestingController);
    const compiled = fixture.nativeElement as HTMLElement;

    http.match('http://localhost:8001/conversations/').forEach((req) => {
      req.flush({
        conversations: [{ id: 'conv-1', title: 'Kept thread', messages: 2 }],
        total: 1,
        page: 1,
        page_size: 50
      });
    });
    fixture.detectChanges();
    expect(compiled.textContent).toContain('Kept thread');

    component.refreshList();
    http.expectOne('http://localhost:8001/conversations/').flush(
      { detail: 'Conversations unavailable' },
      { status: 503, statusText: 'Service Unavailable' }
    );
    fixture.detectChanges();

    expect(component.conversations).toEqual([{ id: 'conv-1', title: 'Kept thread', messages: 2 }]);
    expect(component.connectionError).toBe('Conversations unavailable.');
    expect(compiled.textContent).toContain('Conversations unavailable.');
    expect(compiled.textContent).toContain('Kept thread');
    expect(compiled.textContent).not.toContain('No conversations yet');
  });

  it('does not paint an empty inbox when the first conversation list fails', () => {
    const http = TestBed.inject(HttpTestingController);
    const compiled = fixture.nativeElement as HTMLElement;

    http.match('http://localhost:8001/conversations/').forEach((req) => {
      req.flush(
        { detail: 'Conversations unavailable' },
        { status: 503, statusText: 'Service Unavailable' }
      );
    });
    fixture.detectChanges();

    expect(component.conversations).toEqual([]);
    expect(compiled.textContent).toContain('Conversations unavailable.');
    expect(compiled.textContent).not.toContain('No conversations yet');
  });

  it('reverts a failed rename and shows an honest sentence', () => {
    const http = TestBed.inject(HttpTestingController);
    const compiled = fixture.nativeElement as HTMLElement;
    const conv = { id: 'conv-1', title: 'Kept thread', messages: 2 };

    http.match('http://localhost:8001/conversations/').forEach((req) => {
      req.flush({
        conversations: [conv],
        total: 1,
        page: 1,
        page_size: 50
      });
    });
    fixture.detectChanges();

    component.editingConversationId = conv.id;
    component.editingTitle = 'Renamed thread';
    component.saveTitle(component.conversations[0]);
    http.expectOne('http://localhost:8001/conversations/conv-1').flush(
      { detail: 'Conversation rename unavailable' },
      { status: 503, statusText: 'Service Unavailable' }
    );
    fixture.detectChanges();

    expect(component.conversations[0].title).toBe('Kept thread');
    expect(component.titleError).toBe('Could not rename this conversation.');
    expect(compiled.textContent).toContain('Could not rename this conversation.');
    expect(compiled.textContent).toContain('Kept thread');
    expect(compiled.textContent).not.toContain('Renamed thread');
  });
});
