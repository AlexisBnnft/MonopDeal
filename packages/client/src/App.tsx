import { useSocket } from './hooks/useSocket.ts';
import { useStore } from './store/useStore.ts';
import { Lobby } from './pages/Lobby.tsx';
import { Room } from './pages/Room.tsx';
import { Game } from './pages/Game.tsx';
import { Logo } from './components/Logo.tsx';

export function App() {
  useSocket();
  const { playerName, currentRoom, gameState, errorMsg } = useStore();

  return (
    <>
      {errorMsg && <div className="toast-error">{errorMsg}</div>}
      {!playerName ? <NameEntry /> :
        gameState?.phase === 'playing' || gameState?.phase === 'finished' ? <Game /> :
          currentRoom ? <Room /> :
            <Lobby />}
    </>
  );
}

function NameEntry() {
  const { setPlayerName } = useStore();

  return (
    <div className="center-screen">
      <Logo />
      <p className="subtitle">Le jeu de cartes, en ligne entre amis</p>
      <form
        className="panel name-form"
        onSubmit={(e) => {
          e.preventDefault();
          const name = new FormData(e.currentTarget).get('name') as string;
          if (name.trim()) setPlayerName(name.trim());
        }}
      >
        <input name="name" placeholder="Ton prénom" maxLength={20} autoFocus autoComplete="off" />
        <button type="submit" className="btn btn-primary">Jouer</button>
      </form>
    </div>
  );
}
