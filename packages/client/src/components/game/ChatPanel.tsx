import { useEffect, useRef, useState } from 'react';
import { socket } from '../../socket/index.ts';
import { useStore } from '../../store/useStore.ts';

export function ChatPanel({ myId, onClose }: { myId?: string; onClose: () => void }) {
  const chatMessages = useStore(s => s.chatMessages);
  const [chatInput, setChatInput] = useState('');
  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [chatMessages]);

  function sendChat() {
    const text = chatInput.trim();
    if (!text) return;
    socket.emit('chat:message', { text });
    setChatInput('');
  }

  return (
    <div className="chat-panel">
      <div className="chat-header">
        <span>Chat</span>
        <button className="chat-close" onClick={onClose} aria-label="Fermer le chat">&times;</button>
      </div>
      <div className="chat-messages">
        {chatMessages.map(msg => (
          <div key={msg.id} className={`chat-msg ${msg.playerId === myId ? 'chat-msg-mine' : ''}`}>
            <span className="chat-msg-name">{msg.playerName}</span>
            <span className="chat-msg-text">{msg.text}</span>
          </div>
        ))}
        {chatMessages.length === 0 && <div className="empty-text">Aucun message</div>}
        <div ref={chatEndRef} />
      </div>
      <div className="chat-input-row">
        <input
          value={chatInput}
          onChange={e => setChatInput(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && sendChat()}
          placeholder="Message..."
          maxLength={200}
        />
        <button className="chat-send" onClick={sendChat}>&#9654;</button>
      </div>
    </div>
  );
}
