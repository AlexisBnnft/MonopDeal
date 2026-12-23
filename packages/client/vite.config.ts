import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/socket.io': {
        target: process.env.VITE_DEV_SERVER_TARGET || 'http://localhost:3003',
        ws: true,
      },
    },
  },
});
