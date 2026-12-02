/* Shared inline chess artwork. No external assets or fonts required. */
"use strict";
window.ChessPieces = (() => {
  function pieceSvg(piece){
    const white=piece===piece.toUpperCase(), fill=white?"#fff9e9":"#20343d", stroke=white?"#304a50":"#d8e3d4";
    const paths={
      p:'<circle cx="30" cy="17" r="7.5"/><path d="M25 25h10l-2 9 7 12H20l7-12z"/><path d="M17 46h26v6H17z"/>',
      n:'<path d="M20 46c-1-10 3-16 13-23l-9 2-8 7-6-5 9-15 11-3 4-6 3 9c10 5 11 15 10 23l-2 11z"/><path d="m20 17 5 1" fill="none"/><circle cx="29" cy="17" r="1.4" fill="'+stroke+'" stroke="none"/><path d="M16 46h32v6H16z"/>',
      b:'<path d="M30 6c-11 9-13 15-6 23h12c7-8 5-14-6-23z"/><path d="m31 10-5 9" fill="none" stroke-width="3"/><path d="M25 29h10l-2 9 9 9H18l9-9z"/><path d="M16 47h28v5H16z"/>',
      r:'<path d="M15 9h7v7h5V9h6v7h5V9h7v15H15z"/><path d="M21 24h18l-3 15 6 8H18l6-8z"/><path d="M15 47h30v5H15z"/>',
      q:'<path d="m14 16 8 8 8-13 8 13 8-8-7 24H21z"/><circle cx="13" cy="13" r="3"/><circle cx="30" cy="7" r="3"/><circle cx="47" cy="13" r="3"/><path d="M21 40h18l4 7H17z"/><path d="M15 47h30v5H15z"/>',
      k:'<path d="M27 4h6v6h6v6h-6v6h-6v-6h-6v-6h6z"/><path d="M30 25c-16-12-23 2-12 10l6 5h12l6-5c11-8 4-22-12-10z"/><path d="M24 40h12l7 7H17z"/><path d="M15 47h30v5H15z"/>'
    };
    return `<svg class="chess-piece" viewBox="0 0 60 60" aria-hidden="true"><g fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round">${paths[piece.toLowerCase()]||""}</g></svg>`;
  }
  return { svg: pieceSvg };
})();
