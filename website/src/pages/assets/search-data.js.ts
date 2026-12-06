import { searchIndex } from '../../lib/pages';
export function GET() {
  return new Response('window.SE_SEARCH=' + JSON.stringify(searchIndex()) + ';', { headers: { 'Content-Type': 'text/javascript' } });
}
