const express = require('express');
const cors = require('cors');
const groupedProductsData = require('./grouped_products.json');

const app = express();
const PORT = 3001;

app.use(cors());
app.use(express.json());

app.get('/api/products', (req, res) => {
  res.json(groupedProductsData);
});

app.listen(PORT, () => {
  console.log(`Backend server running on http://localhost:${PORT}`);
});