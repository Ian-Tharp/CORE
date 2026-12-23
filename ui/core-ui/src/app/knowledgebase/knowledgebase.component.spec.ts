import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideNoopAnimations } from '@angular/platform-browser/animations';
import { MatSnackBar } from '@angular/material/snack-bar';

import { KnowledgebaseComponent } from './knowledgebase.component';
import { KnowledgebaseService } from '../services/knowledgebase/knowledgebase.service';
import { FileSource, FileStatus, KnowledgeFile } from '../models/knowledgebase.models';

describe('KnowledgebaseComponent', () => {
  let component: KnowledgebaseComponent;
  let fixture: ComponentFixture<KnowledgebaseComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [KnowledgebaseComponent],
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        provideNoopAnimations()
      ]
    })
      .compileComponents();

    fixture = TestBed.createComponent(KnowledgebaseComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('exposes a semantic search control', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('[aria-label="Open semantic search"]')).toBeTruthy();
  });

  it('shows an honest empty sentence when semantic search returns no hits', () => {
    const http = TestBed.inject(HttpTestingController);
    component.performSemanticSearch('missing topic');
    const req = http.expectOne('http://localhost:8001/knowledgebase/semantic-search');
    expect(req.request.body).toEqual({ query: 'missing topic', limit: 10 });
    req.flush([]);
    expect(component.semanticResults).toEqual([]);
    expect(component.semanticSentence).toBe('No matching knowledge, or embeddings are unavailable.');
  });

  it('shows matching files from semantic search', () => {
    const http = TestBed.inject(HttpTestingController);
    component.performSemanticSearch('core loop');
    const req = http.expectOne('http://localhost:8001/knowledgebase/semantic-search');
    req.flush([
      {
        id: 'doc-1',
        filename: 'loop.md',
        originalName: 'loop.md',
        title: 'Loop notes',
        similarity: 0.91
      }
    ]);
    expect(component.semanticResults).toHaveLength(1);
    expect(component.semanticSentence).toBe('1 matching file');
  });

  it('shows an honest sentence when reprocess fails', () => {
    const http = TestBed.inject(HttpTestingController);
    const snackBar = fixture.debugElement.injector.get(MatSnackBar);
    const openSpy = jest.spyOn(snackBar, 'open');
    const file: KnowledgeFile = {
      id: 'doc-1',
      filename: 'loop.md',
      originalName: 'loop.md',
      size: 12,
      mimeType: 'text/markdown',
      uploadDate: new Date(),
      lastModified: new Date(),
      isGlobal: false,
      source: FileSource.USER_UPLOAD,
      status: FileStatus.READY
    };

    component.processEmbeddings(file);
    const req = http.expectOne('http://localhost:8001/knowledgebase/files/doc-1/process');
    req.flush({ detail: 'Document text unavailable' }, { status: 503, statusText: 'Service Unavailable' });

    expect(openSpy).toHaveBeenCalledWith('Could not reprocess this file', 'Close', { duration: 5000 });
  });

  it('shows an honest sentence when title re-extract fails', () => {
    const http = TestBed.inject(HttpTestingController);
    const snackBar = fixture.debugElement.injector.get(MatSnackBar);
    const openSpy = jest.spyOn(snackBar, 'open');
    const file: KnowledgeFile = {
      id: 'doc-1',
      filename: 'loop.md',
      originalName: 'loop.md',
      size: 12,
      mimeType: 'text/markdown',
      uploadDate: new Date(),
      lastModified: new Date(),
      isGlobal: false,
      source: FileSource.USER_UPLOAD,
      status: FileStatus.READY
    };

    component.onReextractTitle(file);
    const req = http.expectOne('http://localhost:8001/knowledgebase/files/doc-1/reextract-title');
    req.flush({ detail: 'Document text unavailable' }, { status: 503, statusText: 'Service Unavailable' });

    expect(openSpy).toHaveBeenCalledWith('Could not re-extract this title', 'Close', { duration: 4000 });
  });

  it('shows stored chunks when file details load', () => {
    const http = TestBed.inject(HttpTestingController);
    const file: KnowledgeFile = {
      id: 'doc-1',
      filename: 'loop.md',
      originalName: 'loop.md',
      size: 12,
      mimeType: 'text/markdown',
      uploadDate: new Date(),
      lastModified: new Date(),
      isGlobal: false,
      source: FileSource.USER_UPLOAD,
      status: FileStatus.READY
    };

    component.openFileDetails(file);
    const req = http.expectOne('http://localhost:8001/knowledgebase/files/doc-1/embeddings');
    req.flush([
      {
        id: 'chunk-1',
        fileId: 'doc-1',
        chunkIndex: 0,
        chunkText: '# Light Sleep',
        embedding: [],
        embeddingModel: 'nomic-embed-text',
        dimensions: 768,
        createdAt: new Date().toISOString()
      }
    ]);

    expect(component.detailsChunks).toHaveLength(1);
    expect(component.detailsSentence).toBe('1 stored chunk');
  });

  it('shows an honest sentence when stored chunks cannot be loaded', () => {
    const http = TestBed.inject(HttpTestingController);
    const file: KnowledgeFile = {
      id: 'doc-1',
      filename: 'loop.md',
      originalName: 'loop.md',
      size: 12,
      mimeType: 'text/markdown',
      uploadDate: new Date(),
      lastModified: new Date(),
      isGlobal: false,
      source: FileSource.USER_UPLOAD,
      status: FileStatus.READY
    };

    component.openFileDetails(file);
    const req = http.expectOne('http://localhost:8001/knowledgebase/files/doc-1/embeddings');
    req.flush({ detail: 'unavailable' }, { status: 503, statusText: 'Service Unavailable' });

    expect(component.detailsChunks).toEqual([]);
    expect(component.detailsSentence).toBe('Could not load stored chunks.');
  });

  it('keeps prior embedding counts when stats fail', () => {
    const http = TestBed.inject(HttpTestingController);
    const service = TestBed.inject(KnowledgebaseService);
    let statsError = '';
    let embeddings: number | undefined;
    service.statsError$.subscribe(value => statsError = value);
    service.stats$.subscribe(stats => embeddings = stats?.totalEmbeddings);

    service.loadStats().subscribe({ error: () => undefined });
    http.expectOne('http://localhost:8001/knowledgebase/stats').flush({
      totalFiles: 2,
      totalSize: 10,
      filesByType: {},
      filesBySource: {},
      totalEmbeddings: 20,
      processingQueue: 1,
      recentActivity: []
    });
    expect(embeddings).toBe(20);

    service.loadStats().subscribe({ error: () => undefined });
    http.expectOne('http://localhost:8001/knowledgebase/stats').flush(
      { detail: 'Knowledge stats unavailable' },
      { status: 503, statusText: 'Service Unavailable' }
    );

    expect(embeddings).toBe(20);
    expect(statsError).toBe('Knowledge stats unavailable.');
  });

  it('keeps prior files when the file list fails', () => {
    const http = TestBed.inject(HttpTestingController);
    const service = TestBed.inject(KnowledgebaseService);
    let filesError = '';
    let fileCount = 0;
    service.filesError$.subscribe(value => filesError = value);
    service.files$.subscribe(files => fileCount = files.length);

    service.loadFiles().subscribe({ error: () => undefined });
    http.expectOne('http://localhost:8001/knowledgebase/files').flush([
      {
        id: 'doc-1',
        filename: 'loop.md',
        originalName: 'loop.md',
        size: 12,
        mimeType: 'text/markdown',
        uploadDate: new Date().toISOString(),
        lastModified: new Date().toISOString(),
        isGlobal: false,
        source: 'user_upload',
        status: 'ready'
      }
    ]);
    expect(fileCount).toBe(1);

    service.loadFiles().subscribe({ error: () => undefined });
    http.expectOne('http://localhost:8001/knowledgebase/files').flush(
      { detail: 'unavailable' },
      { status: 503, statusText: 'Service Unavailable' }
    );

    expect(fileCount).toBe(1);
    expect(filesError).toBe('Knowledge files unavailable.');
  });

  it('shows an honest sentence when activity cannot be loaded', () => {
    const http = TestBed.inject(HttpTestingController);
    component.recentActivity = [{
      id: 'act-1',
      action: 'upload',
      fileId: 'doc-1',
      fileName: 'loop.md',
      userId: '',
      timestamp: new Date(),
      details: ''
    }];

    component.loadRecentActivity();
    const reqs = http.match('http://localhost:8001/knowledgebase/activity?limit=20');
    expect(reqs.length).toBeGreaterThan(0);
    reqs.forEach(req => {
      req.flush({ detail: 'Knowledge activity unavailable' }, { status: 503, statusText: 'Service Unavailable' });
    });

    expect(component.recentActivity).toHaveLength(1);
    expect(component.activityError).toBe('Knowledge activity unavailable.');
  });
});
