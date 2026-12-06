import { defineConfig } from 'vite';

const API_TARGET = 'http://127.0.0.1:8000';

export default defineConfig({
  server: {
    proxy: {
      '/v1': API_TARGET,
      '/health': API_TARGET,
    },
  },
});
