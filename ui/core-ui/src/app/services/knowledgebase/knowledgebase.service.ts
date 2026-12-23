import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpEventType } from '@angular/common/http';
import { Observable, BehaviorSubject, Subject, of, throwError } from 'rxjs';
import { map, tap, catchError, filter } from 'rxjs/operators';
import {
  KnowledgeFile,
  VectorEmbedding,
  EmbeddingStats,
  FileTag,
  FileMetadata,
  KnowledgebaseFilter,
  KnowledgebaseStats,
  FileUploadRequest,
  FileStatus,
  ActivityLog
} from '../../models/knowledgebase.models';
import {
  KnowledgeAttribution,
  AttributionFilter,
  AttributedKnowledge,
  AttributionStats
} from '../../models/attribution.models';
import { AppConfigService } from '../config/app-config.service';

@Injectable({
  providedIn: 'root'
})
export class KnowledgebaseService {
  private http = inject(HttpClient);
  private cfg = inject(AppConfigService);
  // RSI TODO: Externalize base URL into environment configuration; avoid hard-coded localhost.
  private apiUrl = this.cfg.knowledgebaseUrl;

  // State management
  private filesSubject = new BehaviorSubject<KnowledgeFile[]>([]);
  private filesErrorSubject = new BehaviorSubject<string>('');
  private statsSubject = new BehaviorSubject<KnowledgebaseStats | null>(null);
  private statsErrorSubject = new BehaviorSubject<string>('');
  private uploadProgressSubject = new Subject<{ fileId: string; progress: number }>();
  private uploadStageSubject = new Subject<{ fileId: string; stage: string }>();
  private activeFiltersSubject = new BehaviorSubject<KnowledgebaseFilter>({});

  // Public observables
  files$ = this.filesSubject.asObservable();
  filesError$ = this.filesErrorSubject.asObservable();
  stats$ = this.statsSubject.asObservable();
  statsError$ = this.statsErrorSubject.asObservable();
  uploadProgress$ = this.uploadProgressSubject.asObservable();
  uploadStage$ = this.uploadStageSubject.asObservable();
  activeFilters$ = this.activeFiltersSubject.asObservable();

  // Available tags
  private availableTagsSubject = new BehaviorSubject<FileTag[]>([]);
  availableTags$ = this.availableTagsSubject.asObservable();

  constructor() {
    // Defer initialization to avoid potential circular dependency issues
    setTimeout(() => {
      this.initializeService();
    }, 0);
  }

  private initializeService(): void {
    // Only load if we have a valid HTTP client
    if (this.http) {
      this.loadFiles().subscribe({
        error: () => undefined
      });
      this.loadStats().subscribe({
        error: () => undefined
      });
      this.loadAvailableTags().subscribe({
        error: () => {
          this.availableTagsSubject.next([]);
        }
      });
    }
  }

  // File operations
  loadFiles(filter?: KnowledgebaseFilter): Observable<KnowledgeFile[]> {
    const params = this.buildFilterParams(filter || this.activeFiltersSubject.value);
    
    return this.http.get<KnowledgeFile[]>(`${this.apiUrl}/files`, { params }).pipe(
      map(files => files.map(file => ({
        ...file,
        uploadDate: new Date(file.uploadDate),
        lastModified: new Date(file.lastModified)
      }))),
      tap(files => {
        this.filesSubject.next(files);
        this.filesErrorSubject.next('');
      }),
      catchError((error) => {
        this.filesErrorSubject.next('Knowledge files unavailable.');
        return throwError(() => error);
      })
    );
  }

  getFile(fileId: string): Observable<KnowledgeFile> {
    return this.http.get<KnowledgeFile>(`${this.apiUrl}/files/${fileId}`).pipe(
      map(file => ({
        ...file,
        uploadDate: new Date(file.uploadDate),
        lastModified: new Date(file.lastModified)
      })),
      catchError(this.handleError)
    );
  }

  uploadFile(request: FileUploadRequest): Observable<KnowledgeFile> {
    const formData = new FormData();
    formData.append('file', request.file);
    formData.append('data', JSON.stringify({
      tags: request.tags,
      description: request.description,
      isGlobal: request.isGlobal,
      metadata: request.metadata,
      processImmediately: request.processImmediately
    }));

    // Emit initial stage
    this.uploadStageSubject.next({ fileId: request.file.name, stage: 'uploading' });

    return this.http.post<KnowledgeFile>(`${this.apiUrl}/upload`, formData, {
      reportProgress: true,
      observe: 'events'
    }).pipe(
      map((event: any) => {
        if (event.type === HttpEventType.UploadProgress && event.total) {
          const progress = Math.round(100 * event.loaded / event.total);
          this.uploadProgressSubject.next({ fileId: request.file.name, progress });
          this.uploadStageSubject.next({ fileId: request.file.name, stage: 'uploading' });
          return null;
        }
        if (event.type === HttpEventType.Response) {
          this.uploadProgressSubject.next({ fileId: request.file.name, progress: 100 });
          this.uploadStageSubject.next({ fileId: request.file.name, stage: request.processImmediately ? 'processing' : 'finalizing' });
          return event.body as KnowledgeFile;
        }
        return null;
      }),
      filter((file): file is KnowledgeFile => file !== null),
      tap(file => {
        if (file) {
          const currentFiles = this.filesSubject.value;
          this.filesSubject.next([file, ...currentFiles]);
          this.loadStats();
          this.uploadStageSubject.next({ fileId: request.file.name, stage: 'complete' });
          // After upload, if processing or missing model/chunks, refresh until ready
          this.refreshFileUntilReady(file.id).subscribe();
        }
      }),
      catchError((err) => {
        this.uploadStageSubject.next({ fileId: request.file.name, stage: 'error' });
        return this.handleError(err);
      })
    );
  }

  deleteFile(fileId: string): Observable<void> {
    return this.http.delete<void>(`${this.apiUrl}/files/${fileId}`).pipe(
      tap(() => {
        const currentFiles = this.filesSubject.value;
        this.filesSubject.next(currentFiles.filter(f => f.id !== fileId));
        this.loadStats();
      }),
      catchError(this.handleError)
    );
  }

  // Vector embedding operations
  getEmbeddingStats(fileId: string): Observable<EmbeddingStats> {
    return this.http.get<EmbeddingStats>(`${this.apiUrl}/files/${fileId}/embeddings/stats`).pipe(
      catchError(this.handleError)
    );
  }

  getEmbeddings(fileId: string): Observable<VectorEmbedding[]> {
    return this.http.get<VectorEmbedding[]>(`${this.apiUrl}/files/${fileId}/embeddings`).pipe(
      map(rows => (rows || []).map(row => ({
        ...row,
        createdAt: row.createdAt ? new Date(row.createdAt) : new Date()
      }))),
      catchError((err) => throwError(() => err))
    );
  }

  processFileEmbeddings(fileId: string): Observable<EmbeddingStats> {
    // Optimistically mark processing, then flip to READY on success
    this.updateFileStatus(fileId, FileStatus.PROCESSING);
    return this.http.post<any>(`${this.apiUrl}/files/${fileId}/process`, {}).pipe(
      tap((resp) => {
        // Backend returns { fileId, status: 'ready' }
        if (resp && resp.status && String(resp.status).toLowerCase() === 'ready') {
          this.updateFileStatus(fileId, FileStatus.READY);
        }
        // Ensure model/chunk counts are refreshed
        this.refreshFileUntilReady(fileId).subscribe();
      }),
      catchError((err) => {
        this.updateFileStatus(fileId, FileStatus.ERROR);
        return this.handleError(err);
      })
    );
  }

  // Re-extract a better title for the document
  reextractTitle(fileId: string): Observable<{ fileId: string; title?: string; updated: boolean }> {
    return this.http.post<{ fileId: string; title?: string; updated: boolean }>(`${this.apiUrl}/files/${fileId}/reextract-title`, {}).pipe(
      tap(res => {
        if (res.updated && res.title) {
          const current = this.filesSubject.value.map(f => f.id === fileId ? { ...f, title: res.title } : f);
          this.filesSubject.next(current);
        }
      }),
      catchError(this.handleError)
    );
  }

  // Metadata and tagging
  getFileMetadata(fileId: string): Observable<FileMetadata> {
    return this.http.get<FileMetadata>(`${this.apiUrl}/files/${fileId}/metadata`).pipe(
      catchError(this.handleError)
    );
  }

  updateFileMetadata(fileId: string, metadata: Partial<FileMetadata>): Observable<FileMetadata> {
    return this.http.patch<FileMetadata>(`${this.apiUrl}/files/${fileId}/metadata`, metadata).pipe(
      catchError(this.handleError)
    );
  }

  addTag(fileId: string, tag: string): Observable<void> {
    return this.http.post<void>(`${this.apiUrl}/files/${fileId}/tags`, { tag }).pipe(
      catchError(this.handleError)
    );
  }

  removeTag(fileId: string, tagId: string): Observable<void> {
    return this.http.delete<void>(`${this.apiUrl}/files/${fileId}/tags/${tagId}`).pipe(
      catchError(this.handleError)
    );
  }

  // Search and filtering
  searchFiles(query: string): Observable<KnowledgeFile[]> {
    return this.http.get<KnowledgeFile[]>(`${this.apiUrl}/search`, {
      params: { q: query }
    }).pipe(
      map(files => files.map(file => ({
        ...file,
        uploadDate: new Date(file.uploadDate),
        lastModified: new Date(file.lastModified)
      }))),
      catchError(this.handleError)
    );
  }

  semanticSearch(query: string, limit: number = 10): Observable<Array<KnowledgeFile & { similarity: number }>> {
    return this.http.post<Array<KnowledgeFile & { similarity: number }>>(`${this.apiUrl}/semantic-search`, {
      query,
      limit
    }).pipe(
      catchError(this.handleError)
    );
  }

  applyFilter(filter: KnowledgebaseFilter): void {
    this.activeFiltersSubject.next(filter);
    this.loadFiles(filter);
  }

  clearFilters(): void {
    this.activeFiltersSubject.next({});
    this.loadFiles();
  }

  // Stats and activity
  loadStats(): Observable<KnowledgebaseStats> {
    return this.http.get<KnowledgebaseStats>(`${this.apiUrl}/stats`).pipe(
      tap(stats => {
        this.statsSubject.next(stats);
        this.statsErrorSubject.next('');
      }),
      catchError((error) => {
        console.error('Failed to load stats:', error);
        this.statsErrorSubject.next('Knowledge stats unavailable.');
        return throwError(() => error);
      })
    );
  }

  getRecentActivity(limit: number = 20): Observable<ActivityLog[]> {
    return this.http.get<ActivityLog[]>(`${this.apiUrl}/activity`, {
      params: { limit: limit.toString() }
    }).pipe(
      map(activities => activities.map(activity => ({
        ...activity,
        timestamp: new Date(activity.timestamp)
      }))),
      catchError((err) => throwError(() => err))
    );
  }

  // Tag management
  loadAvailableTags(): Observable<FileTag[]> {
    return this.http.get<FileTag[]>(`${this.apiUrl}/tags`).pipe(
      tap(tags => this.availableTagsSubject.next(tags)),
      catchError(this.handleError)
    );
  }

  createTag(tag: Omit<FileTag, 'id'>): Observable<FileTag> {
    return this.http.post<FileTag>(`${this.apiUrl}/tags`, tag).pipe(
      tap(newTag => {
        const currentTags = this.availableTagsSubject.value;
        this.availableTagsSubject.next([...currentTags, newTag]);
      }),
      catchError(this.handleError)
    );
  }

  // Helper methods
  private buildFilterParams(filter: KnowledgebaseFilter): any {
    const params: any = {};
    
    if (filter.searchQuery) {params.q = filter.searchQuery;}
    if (filter.tags?.length) {params.tags = filter.tags.join(',');}
    if (filter.fileTypes?.length) {params.types = filter.fileTypes.join(',');}
    if (filter.sources?.length) {params.sources = filter.sources.join(',');}
    if (filter.status?.length) {params.status = filter.status.join(',');}
    if (filter.isGlobal !== undefined) {params.global = filter.isGlobal.toString();}
    if (filter.userId) {params.userId = filter.userId;}
    if (filter.dateRange) {
      params.startDate = filter.dateRange.start.toISOString();
      params.endDate = filter.dateRange.end.toISOString();
    }
    
    return params;
  }

  private updateFileStatus(fileId: string, status: FileStatus): void {
    const currentFiles = this.filesSubject.value;
    const updatedFiles = currentFiles.map(file =>
      file.id === fileId ? { ...file, status } : file
    );
    this.filesSubject.next(updatedFiles);
  }

  // Poll the backend for file details until we see READY and metadata populated
  private refreshFileUntilReady(
    fileId: string,
    maxAttempts: number = 80,
    intervalMs: number = 1500
  ): Observable<KnowledgeFile | null> {
    return new Observable<KnowledgeFile | null>((subscriber) => {
      let attempts = 0;
      const tick = () => {
        attempts += 1;
        this.getFile(fileId).subscribe({
          next: (file) => {
            // Update the file in the list
            const current = this.filesSubject.value.map(f => f.id === file.id ? {
              ...f,
              ...file
            } : f);
            this.filesSubject.next(current);
            const ready = String(file.status).toLowerCase() === 'ready';
            const metaPresent = !!(file.embeddingModel) && (file.chunkCount !== undefined);
            if ((ready && metaPresent) || attempts >= maxAttempts) {
              subscriber.next(file);
              subscriber.complete();
            } else {
              setTimeout(tick, intervalMs);
            }
          },
          error: () => {
            if (attempts >= maxAttempts) {
              subscriber.next(null);
              subscriber.complete();
            } else {
              setTimeout(tick, intervalMs);
            }
          }
        });
      };
      tick();
    });
  }

  private handleError(error: any): Observable<any> {
    console.error('Knowledgebase service error:', error);
    // RSI TODO: Return type-safe defaults per call site (e.g., empty arrays for lists, null/undefined for singletons) instead of `any`.
    // RSI TODO: Consider centralized HttpInterceptor for auth, base URL, and error handling.
    // Instead of throwing error, return empty data for development
    if (error.status === 404 || error.status === 0) {
      console.warn('API endpoint not available, returning empty data');
      return of([]);
    }
    if (error.status === 409) {
      return throwError(() => ({ ...error, message: 'duplicate' }));
    }
    return throwError(() => error);
  }

  // Knowledge Attribution API
  getAttributions(filter?: AttributionFilter): Observable<KnowledgeAttribution[]> {
    const params = this.buildAttributionFilterParams(filter || {});
    return this.http.get<KnowledgeAttribution[]>(`${this.apiUrl}/attributions`, { params }).pipe(
      map(attributions => attributions.map(attr => ({
        ...attr,
        timestamp: new Date(attr.timestamp)
      }))),
      catchError(this.handleError)
    );
  }

  getAttributedKnowledge(filter?: AttributionFilter): Observable<AttributedKnowledge[]> {
    const params = this.buildAttributionFilterParams(filter || {});
    return this.http.get<AttributedKnowledge[]>(`${this.apiUrl}/attributed-knowledge`, { params }).pipe(
      map(knowledge => knowledge.map(k => ({
        ...k,
        attribution: {
          ...k.attribution,
          timestamp: new Date(k.attribution.timestamp)
        }
      }))),
      catchError(this.handleError)
    );
  }

  getAttributionStats(): Observable<AttributionStats> {
    return this.http.get<AttributionStats>(`${this.apiUrl}/attributions/stats`).pipe(
      catchError(this.handleError)
    );
  }

  verifyAttribution(attributionId: string): Observable<KnowledgeAttribution> {
    return this.http.post<KnowledgeAttribution>(`${this.apiUrl}/attributions/${attributionId}/verify`, {}).pipe(
      map(attr => ({
        ...attr,
        timestamp: new Date(attr.timestamp)
      })),
      catchError(this.handleError)
    );
  }

  private buildAttributionFilterParams(filter: AttributionFilter): any {
    const params: any = {};
    
    if (filter.instanceId) {params.instanceId = filter.instanceId;}
    if (filter.searchQuery) {params.q = filter.searchQuery;}
    if (filter.verificationStatus?.length) {
      params.status = filter.verificationStatus.join(',');
    }
    if (filter.dateRange) {
      params.startDate = filter.dateRange.start.toISOString();
      params.endDate = filter.dateRange.end.toISOString();
    }
    
    return params;
  }

  // Utility methods for file size formatting
  formatFileSize(bytes: number): string {
    if (bytes === 0) {return '0 Bytes';}
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }
} 