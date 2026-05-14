"""
evidence/views.py
Handles image upload, YOLO detection, and evidence retrieval.
"""
from rest_framework.views    import APIView
from rest_framework.response import Response
from rest_framework          import status
from django.shortcuts        import get_object_or_404

from .models        import Evidence
from cases.models   import Case
from .yolo_bridge   import detect_evidence


class EvidenceUploadView(APIView):
    """POST /api/evidence/upload/ — upload image and run YOLO detection."""

    def post(self, request):
        image   = request.FILES.get('image')
        case_id = request.data.get('case_id')

        if not image:
            return Response({'error': 'No image provided.'},
                            status=status.HTTP_400_BAD_REQUEST)
        if not case_id:
            return Response({'error': 'case_id is required.'},
                            status=status.HTTP_400_BAD_REQUEST)

        case = get_object_or_404(Case, pk=case_id)

        # Save evidence record
        evidence = Evidence.objects.create(
            case           = case,
            image          = image,
            image_filename = image.name,
            notes          = request.data.get('notes', ''),
        )

        # Run YOLO detection
        try:
            result = detect_evidence(evidence.image.path)

            evidence.detections       = result['detections']
            evidence.total_objects    = result['total_objects']
            evidence.overall_risk     = result['overall_risk']
            evidence.weapons_found    = result['weapons_found']
            evidence.detection_summary= result['summary']
            evidence.processed        = True

            # Save annotated image path
            from django.core.files import File
            from pathlib import Path
            ann_path = Path(result['annotated_path'])
            if ann_path.exists():
                with open(ann_path, 'rb') as f:
                    evidence.annotated_image.save(
                        ann_path.name, File(f), save=False
                    )
        except Exception as e:
            evidence.error_message = str(e)
            evidence.processed     = False

        evidence.save()

        return Response({
            'id':              evidence.pk,
            'case_id':         case.pk,
            'case_number':     case.case_number,
            'image_url':       request.build_absolute_uri(evidence.image.url),
            'annotated_url':   request.build_absolute_uri(
                                 evidence.annotated_image.url)
                               if evidence.annotated_image else None,
            'detections':      evidence.detections,
            'total_objects':   evidence.total_objects,
            'overall_risk':    evidence.overall_risk,
            'risk_color':      evidence.get_risk_color(),
            'weapons_found':   evidence.weapons_found,
            'summary':         evidence.detection_summary,
            'processed':       evidence.processed,
            'error':           evidence.error_message,
        }, status=status.HTTP_201_CREATED)


class EvidenceListView(APIView):
    """GET /api/evidence/?case_id=1 — list evidence for a case."""

    def get(self, request):
        case_id = request.query_params.get('case_id')
        qs = Evidence.objects.all()
        if case_id:
            qs = qs.filter(case_id=case_id)

        data = []
        for e in qs:
            data.append({
                'id':            e.pk,
                'case_id':       e.case_id,
                'image_url':     request.build_absolute_uri(e.image.url)
                                 if e.image else None,
                'annotated_url': request.build_absolute_uri(e.annotated_image.url)
                                 if e.annotated_image else None,
                'total_objects': e.total_objects,
                'overall_risk':  e.overall_risk,
                'risk_color':    e.get_risk_color(),
                'weapons_found': e.weapons_found,
                'summary':       e.detection_summary,
                'processed':     e.processed,
                'created_at':    e.created_at.isoformat(),
            })
        return Response(data)


class EvidenceDetailView(APIView):
    """GET/DELETE /api/evidence/<pk>/"""

    def get(self, request, pk):
        e = get_object_or_404(Evidence, pk=pk)
        return Response({
            'id':            e.pk,
            'case_id':       e.case_id,
            'notes':         e.notes,
            'image_url':     request.build_absolute_uri(e.image.url)
                             if e.image else None,
            'annotated_url': request.build_absolute_uri(e.annotated_image.url)
                             if e.annotated_image else None,
            'detections':    e.detections,
            'total_objects': e.total_objects,
            'overall_risk':  e.overall_risk,
            'risk_color':    e.get_risk_color(),
            'weapons_found': e.weapons_found,
            'summary':       e.detection_summary,
            'processed':     e.processed,
            'created_at':    e.created_at.isoformat(),
        })

    def delete(self, request, pk):
        e = get_object_or_404(Evidence, pk=pk)
        e.delete()
        return Response({'message': 'Evidence deleted.'})