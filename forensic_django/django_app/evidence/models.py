"""
evidence/models.py
Stores uploaded images and YOLO detection results.
"""
from django.db import models
from cases.models import Case
import json


class Evidence(models.Model):

    RISK_CHOICES = [
        ('none',     'None'),
        ('low',      'Low'),
        ('moderate', 'Moderate'),
        ('high',     'High'),
        ('critical', 'Critical'),
    ]

    # ── Links ─────────────────────────────────────────────────────
    case           = models.ForeignKey(Case, on_delete=models.CASCADE,
                                       related_name='evidence_set')

    # ── Uploaded image ────────────────────────────────────────────
    image          = models.ImageField(upload_to='uploads/images/%Y/%m/')
    image_filename = models.CharField(max_length=255, blank=True)
    notes          = models.TextField(blank=True)

    # ── YOLO detection results ────────────────────────────────────
    annotated_image    = models.ImageField(
                           upload_to='results/annotated/%Y/%m/',
                           null=True, blank=True)
    detections_json    = models.TextField(default='[]')
    total_objects      = models.IntegerField(default=0)
    overall_risk       = models.CharField(max_length=20,
                                          choices=RISK_CHOICES, default='none')
    weapons_found      = models.BooleanField(default=False)
    detection_summary  = models.JSONField(default=dict, blank=True)

    # ── Status ────────────────────────────────────────────────────
    processed      = models.BooleanField(default=False)
    error_message  = models.TextField(blank=True)
    created_at     = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"Evidence #{self.pk} — Case {self.case.case_number}"

    @property
    def detections(self):
        try:
            return json.loads(self.detections_json)
        except Exception:
            return []

    @detections.setter
    def detections(self, value):
        self.detections_json = json.dumps(value)

    def get_risk_color(self):
        return {
            'none':     '#6b7280',
            'low':      '#22c55e',
            'moderate': '#f59e0b',
            'high':     '#ef4444',
            'critical': '#8b5cf6',
        }.get(self.overall_risk, '#6b7280')