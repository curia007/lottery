import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';

const MODEL_ID = 'lottery-agent-v4';

function App() {
  const [messages, setMessages] = useState([]);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);

  async function send(event) {
    event.preventDefault();
    if (!text.trim() || busy) return;

    const next = [...messages, { role: 'user', content: text }];
    setMessages(next);
    setText('');
    setBusy(true);

    try {
      const response = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: MODEL_ID, messages: next }),
      });
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      setMessages([...next, data.choices[0].message]);
    } catch (error) {
      setMessages([...next, { role: 'assistant', content: String(error) }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main>
      <h1>Lottery Agent V4</h1>
      <p>Historical analysis and experimental rankings — not reliable winning predictions.</p>

      {messages.map((message, index) => (
        <section
          key={index}
          style={{ background: 'white', padding: 16, margin: '12px 0', borderRadius: 12 }}
        >
          <strong>{message.role === 'user' ? 'You' : 'Agent'}</strong>
          <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{message.content}</pre>
        </section>
      ))}

      <form onSubmit={send} style={{ display: 'flex', gap: 8 }}>
        <input
          style={{ flex: 1, padding: 12 }}
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Show Pick 3 night statistics"
        />
        <button disabled={busy}>{busy ? 'Working…' : 'Send'}</button>
      </form>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
