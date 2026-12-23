import { Component, OnInit, ChangeDetectionStrategy } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ChatWindowComponent } from '../shared/chat-window/chat-window.component';
import { MatButtonModule } from '@angular/material/button';
import { MatIconModule } from '@angular/material/icon';
import { MatCardModule } from '@angular/material/card';
import { ConversationsService } from '../services/conversations/conversations.service';
import { EnginePlaygroundComponent } from './engine-playground.component';
import { FormsModule } from '@angular/forms';
import { MatProgressSpinnerModule } from '@angular/material/progress-spinner';

interface ConversationSummary {
  id: string;
  title: string;
  messages: number;
}

@Component({
  selector: 'app-conversations-page',
  templateUrl: './conversations-page.component.html',
  styleUrl: './conversations-page.component.scss',
  changeDetection: ChangeDetectionStrategy.Eager,
  imports: [
    CommonModule,
    FormsModule,
    ChatWindowComponent,
    MatButtonModule,
    MatIconModule,
    MatCardModule,
    MatProgressSpinnerModule,
    EnginePlaygroundComponent
  ]
})
export class ConversationsPageComponent implements OnInit {
  // RSI TODO: Extract API base URL to a centralized config/environment service and avoid hard-coding.
  // RSI TODO: Move conversations fetching/updating into a dedicated `ConversationsService` for testability and reuse.
  // RSI TODO: Convert state to Angular Signals for simpler change detection and performance tuning.
  conversations: ConversationSummary[] = [];
  selectedConversationId?: string;
  editingConversationId?: string;
  editingTitle: string = '';
  
  // Connection status tracking
  isLoading: boolean = false;
  isConnected: boolean = true;
  connectionError: string = '';
  titleError: string = '';

  constructor(private readonly conversationsSvc: ConversationsService) {}

  ngOnInit(): void {
    this.refreshList();
  }

  refreshList(): void {
    this.isLoading = true;
    this.connectionError = '';

    this.conversationsSvc.list().subscribe({
      next: (data) => {
        this.conversations = data;
        this.isConnected = true;
        this.isLoading = false;
      },
      error: () => {
        this.isConnected = false;
        this.connectionError = 'Conversations unavailable.';
        this.isLoading = false;
      }
    });
  }

  retryConnection(): void {
    this.refreshList();
  }

  selectConversation(id: string): void {
    this.selectedConversationId = id;
    this.editingConversationId = undefined;
  }

  startNewConversation(): void {
    // Simply clear selection; chat window will create new conversation on first send.
    this.selectedConversationId = undefined;
  }

  onConversationCreated(id: string): void {
    this.selectedConversationId = id;
    this.refreshList();
  }

  beginEdit(conv: ConversationSummary, event: Event): void {
    event.stopPropagation();
    this.editingConversationId = conv.id;
    this.editingTitle = conv.title;
  }

  saveTitle(conv: ConversationSummary): void {
    const newTitle = this.editingTitle.trim();
    if (!newTitle || newTitle === conv.title) {
      this.editingConversationId = undefined;
      return;
    }

    const previousTitle = conv.title;
    conv.title = newTitle;
    this.titleError = '';

    this.conversationsSvc.updateTitle(conv.id, newTitle).subscribe({
      next: () => {
        this.editingConversationId = undefined;
      },
      error: () => {
        conv.title = previousTitle;
        this.editingConversationId = undefined;
        this.titleError = 'Could not rename this conversation.';
      }
    });
  }
}
