import { defineConfig } from 'astro/config';

// Deployed at https://ak11105.github.io/ServEasy/
export default defineConfig({
  site: 'https://ak11105.github.io',
  base: '/ServEasy',
  trailingSlash: 'ignore',
  build: { format: 'file', inlineStylesheets: 'auto' },
  devToolbar: { enabled: false },
});
