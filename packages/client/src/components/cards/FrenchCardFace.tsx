import {
  displayName, SET_SIZE, type ActionCard, type ActionType, type AnyCard,
  type PropertyCard, type PropertyColor, type RentCard, type WildcardCard,
} from '@monopoly-deal/shared';

// The printed palette differs from the UI swatches. Coordinates are in the
// native 360 px card grid, so artwork and type scale and rotate together.
const BAND: Record<PropertyColor, string> = {
  brown: '#884b22', blue: '#4361a4', green: '#5bb62a', light_blue: '#bed9f2',
  orange: '#f2960f', pink: '#c92c7e', railroad: '#000', red: '#da0c14',
  yellow: '#fdef03', utility: '#c9e3a1',
};

function heading(text: string, y: number, size: number, width: number, x = 180) {
  return (
    <text x={x} y={y} fontFamily="var(--font-display)" fontSize={size}
      textLength={width} lengthAdjust="spacingAndGlyphs">{text}</text>
  );
}

function Property({ card }: { card: PropertyCard }) {
  const { color } = card;
  const station = color === 'railroad';
  const icons = station || color === 'utility';
  const name = displayName(card).toUpperCase();
  const split = name.lastIndexOf(' ');
  const first = name.slice(0, split);
  const last = name.slice(split + 1);
  const fullY = station ? 513 : SET_SIZE[color] === 2 ? 369 : 451;
  return (
    <>
      {/* Keep the value medallion and the pictograms on either side. */}
      <path fill={BAND[color]} d={icons
        ? 'M87 49H306V87H267V125H93V87H78L87 61Z'
        : 'M87 49H330V126H38V88H68L83 67Z'} />
      <g fill={station ? 'white' : 'black'}>
        {heading(first, 79, 27, Math.min(206, first.length * 19), first.length >= 10 ? 196 : 180)}
        {heading(last, 115, 29, Math.min(station ? 162 : icons ? 177 : 287, last.length * 21))}
      </g>
      <g transform={station ? 'translate(0 -29)' : undefined}>
        <rect x="20" y="188" width="320" height="57" fill="white" />
        <text x="100" y="214" fontSize="17">Nombre de</text>
        <text x="100" y="235" fontSize="17">propriétés</text>
        {heading('LOYER', 234, 35, 116, 270)}
      </g>
      <rect x="133" y={fullY - 21} width="103" height="42" fill="white" />
      {heading('SÉRIE', fullY - 3, 17, 55, 185)}
      {heading('COMPLÈTE', fullY + 16, 17, 96, 185)}
    </>
  );
}

function JokerHalf({ color }: { color: PropertyColor }) {
  const fullY = 290 + (SET_SIZE[color] - 2) * 55;
  return (
    <>
      <path fill={BAND[color]} d="M92 37H250V78H288V112H271V135H88V112H67V85L74 77H92Z" />
      <g fill={color === 'railroad' ? 'white' : 'black'}>
        {heading('PROPRIÉTÉ', 66, 24, 144)}
        {heading('JOKER', 108, 46, 167)}
        <text x="180" y="128" fontSize="15">Carte réversible</text>
      </g>
      <rect x="221" y="161" width="115" height="50" fill="white" />
      {heading('LOYER', 202, 34, 112, 274)}
      <rect x="230" y={fullY - 15} width="69" height="30" fill="white" />
      {heading('SÉRIE', fullY - 2, 12, 38, 265)}
      {heading('COMPLÈTE', fullY + 11, 12, 64, 265)}
    </>
  );
}

function Joker({ card }: { card: WildcardCard }) {
  if (card.colors === 'all') return (
    <>
      <rect x="23" y="63" width="314" height="37" fill="white" />
      {heading('JOKER PROPRIÉTÉ', 92, 29, 289)}
      <rect x="10" y="445" width="340" height="95" fill="white" />
      <g fontSize="21">
        <text x="180" y="467">Ce joker peut compléter</text>
        <text x="180" y="494">n’importe quelle série.</text>
        <text x="180" y="521">Il n’a aucune valeur monétaire.</text>
      </g>
    </>
  );
  return (
    <>
      <JokerHalf color={card.colors[0]} />
      <g transform="rotate(180 180 292)"><JokerHalf color={card.colors[1]} /></g>
    </>
  );
}

const YELLOW = '#f9f4a2';
const GREEN = '#eaf5cd';
const BLUE = '#bfe0e8';

// The title area leaves room for the original arrow, cake and buildings.
const ACTIONS: Record<ActionType | 'rent' | 'wildRent', {
  paper: string;
  title: React.ReactNode;
  lines: string[];
}> = {
  pass_go: {
    paper: YELLOW,
    title: <>{heading('PASSEZ PAR', 233, 27, 149)}{heading('LA CASE', 264, 31, 135)}{heading('DÉPART', 319, 51, 199)}</>,
    lines: ['Piochez 2 cartes', 'supplémentaires.'],
  },
  deal_breaker: {
    paper: '#ba96c7',
    title: <>{heading('RUPTURE', 265, 39, 183)}{heading('DE', 301, 30, 52)}{heading('TRANSACTION', 342, 34, 195)}</>,
    lines: ['Volez une série complète', 'à un adversaire,', 'bâtiments compris.'],
  },
  just_say_no: {
    paper: BLUE,
    title: heading('NON !', 316, 74, 199),
    lines: ['Annulez une action', 'jouée contre vous,', 'même un autre « Non ! ».'],
  },
  sly_deal: {
    paper: GREEN,
    title: <>{heading('VOL DE', 283, 48, 177)}{heading('PROPRIÉTÉ', 335, 42, 199)}</>,
    lines: ['Volez une propriété', 'd’une série incomplète', 'à un adversaire.'],
  },
  forced_deal: {
    paper: GREEN,
    title: <>{heading('MARCHÉ', 284, 47, 198)}{heading('FORCÉ', 339, 50, 165)}</>,
    lines: ['Échangez une propriété', 'avec un adversaire.', 'Hors séries complètes.'],
  },
  debt_collector: {
    paper: GREEN,
    title: <>{heading('COLLECTEUR', 264, 34, 195)}{heading('DE', 301, 29, 50)}{heading('DETTES', 346, 44, 168)}</>,
    lines: ['Un adversaire de votre', 'choix vous doit 5 M.'],
  },
  its_my_birthday: {
    paper: '#fadfb3',
    title: <>{heading('C’EST VOTRE', 244, 29, 177)}{heading('ANNIVERSAIRE !', 289, 33, 212)}</>,
    lines: ['Chaque adversaire', 'vous donne 2 M.'],
  },
  house: {
    paper: GREEN,
    title: heading('MAISON', 365, 41, 158),
    lines: ['Sur une série complète,', 'augmentez le loyer de 3 M.', 'Sauf gares et', 'services publics.'],
  },
  hotel: {
    paper: BLUE,
    title: heading('HÔTEL', 365, 42, 147),
    lines: ['Sur une série complète', 'avec une maison,', 'augmentez le loyer de 4 M.'],
  },
  double_the_rent: {
    paper: YELLOW,
    title: <>{heading('LOYER', 283, 52, 164)}{heading('DOUBLE', 338, 48, 192)}</>,
    lines: ['Jouez avec une carte', 'Loyer pour doubler', 'le montant du loyer.'],
  },
  rent: {
    paper: YELLOW,
    title: heading('LOYER', 306, 43, 145),
    lines: ['Chaque adversaire paie', 'le loyer de vos propriétés', 'de l’une de ces couleurs.'],
  },
  wildRent: {
    paper: GREEN,
    title: heading('LOYER', 306, 43, 145),
    lines: ['Choisissez un adversaire', 'et faites-lui payer le loyer', 'd’une de vos séries.'],
  },
};

function Action({ card }: { card: ActionCard | RentCard }) {
  const key = card.type === 'action' ? card.actionType : card.colors === 'all' ? 'wildRent' : 'rent';
  const { paper, title, lines } = ACTIONS[key];
  const building = key === 'house' || key === 'hotel';
  const rows = building ? lines : [...lines, 'Jouez au centre de la table.'];
  return (
    <>
      <rect x="76" y="96" width="208" height="43" fill={paper} />
      {heading('CARTE ACTION', 125, 27, 206)}
      <g fill="white">
        {building ? <rect x="98" y="323" width="165" height="46" />
          : key === 'its_my_birthday' ? <path d="M68 302V292A112 112 0 0 1 292 292V302Z" />
          : key === 'pass_go' ? <rect x="116" y="201" width="128" height="124" />
          : <circle cx="180" cy="292" r={card.type === 'rent' ? 80 : 113} />}
      </g>
      {title}
      <path fill={paper} d="M68 419H292V496Q275 504 268 522H68Z" />
      <g transform="translate(180 471) scale(.84 1)">
        {rows.map((row, i) => (
          <text key={i} y={(i - (rows.length - 1) / 2) * 23 + 6}
            fontSize={!building && i === rows.length - 1 ? 16 : 19}>{row}</text>
        ))}
      </g>
    </>
  );
}

export function FrenchCardFace({ card, src }: { card: AnyCard; src: string }) {
  if (card.type === 'money') return <img className="mcard-img" src={src} alt={displayName(card)} draggable={false} />;
  const height = card.type === 'action' || card.type === 'rent' ? 585 : 584;
  return (
    <svg className="mcard-img" viewBox={`0 0 360 ${height}`} preserveAspectRatio="none"
      role="img" aria-label={`${displayName(card)} — ${card.description}`}
      textAnchor="middle" fontFamily="Arial, sans-serif" fontWeight="bold"
      style={{ textTransform: 'none', letterSpacing: 'normal' }}>
      <image href={src} width="360" height={height} />
      {card.type === 'property' ? <Property card={card} />
        : card.type === 'property_wildcard' ? <Joker card={card} />
        : <Action card={card} />}
    </svg>
  );
}
