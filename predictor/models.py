from django.db import models
from django.utils import timezone

class StockPrediction(models.Model):
    """Store stock price predictions"""
    date = models.DateField()
    predicted_price = models.DecimalField(max_digits=10, decimal_places=2)
    actual_price = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    prediction_type = models.CharField(max_length=20, choices=[('historical', 'Historical'), ('future', 'Future')])
    created_at = models.DateTimeField(default=timezone.now)
    
    class Meta:
        ordering = ['-date']
        
    def __str__(self):
        return f"{self.date} - Predicted: ₹{self.predicted_price}"

class StockData(models.Model):
    """Store historical stock data"""
    date = models.DateField(unique=True)
    open_price = models.DecimalField(max_digits=10, decimal_places=2)
    high_price = models.DecimalField(max_digits=10, decimal_places=2)
    low_price = models.DecimalField(max_digits=10, decimal_places=2)
    close_price = models.DecimalField(max_digits=10, decimal_places=2)
    adj_close = models.DecimalField(max_digits=10, decimal_places=2)
    volume = models.BigIntegerField()
    
    class Meta:
        ordering = ['-date']
        
    def __str__(self):
        return f"{self.date} - Close: ₹{self.close_price}"

