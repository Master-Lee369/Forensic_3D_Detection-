"""
reconstruction/views.py
Triggers 3D scene reconstruction and serves .ply files.
"""
from rest_framework.views    import APIView
from rest_framework.response import Response
from rest_framework          import status
from django.shortcuts        import get_object_or_404
from django.conf             import settings
from pathlib                 import Path

from .models          import SceneReconstruction
from .scene_builder   import reconstruct_scene
from cases.models     import Case
from evidence.models  import Evidence


class ReconstructView(APIView):
    """POST /api/reconstruct/ — build 3D scene from evidence image."""

    def post(self, request):
        evidence_id = request.data.get('evidence_id')
        case_id     = request.data.get('case_id')

        if not evidence_id:
            return Response({'error': 'evidence_id required.'},
                            status=status.HTTP_400_BAD_REQUEST)

        evidence = get_object_or_404(Evidence, pk=evidence_id)
        case     = evidence.case

        # Run reconstruction pipeline
        result = reconstruct_scene(evidence.image.path, case.pk)

        rec = SceneReconstruction.objects.create(
            case          = case,
            evidence      = evidence,
            scene_name    = result.get('scene_name', ''),
            total_points  = result.get('total_points', 0),
            num_clusters  = result.get('num_clusters', 0),
            clusters_json = result.get('clusters', []),
            success       = result.get('success', False),
            error_message = result.get('error', ''),
        )

        if result.get('success') and result.get('ply_path'):
            from django.core.files import File
            ply_path = Path(result['ply_path'])
            if ply_path.exists():
                with open(ply_path, 'rb') as f:
                    rec.ply_file.save(ply_path.name, File(f), save=True)

        ply_url = None
        if rec.ply_file:
            ply_url = request.build_absolute_uri(rec.ply_file.url)

        return Response({
            'id':           rec.pk,
            'case_id':      case.pk,
            'evidence_id':  evidence.pk,
            'scene_name':   rec.scene_name,
            'ply_url':      ply_url,
            'total_points': rec.total_points,
            'num_clusters': rec.num_clusters,
            'clusters':     rec.clusters_json,
            'success':      rec.success,
            'error':        rec.error_message,
        }, status=status.HTTP_201_CREATED)


class ReconstructionListView(APIView):
    """GET /api/reconstructions/?case_id=1"""

    def get(self, request):
        case_id = request.query_params.get('case_id')
        qs = SceneReconstruction.objects.all()
        if case_id:
            qs = qs.filter(case_id=case_id)

        data = [{
            'id':           r.pk,
            'case_id':      r.case_id,
            'evidence_id':  r.evidence_id,
            'scene_name':   r.scene_name,
            'ply_url':      request.build_absolute_uri(r.ply_file.url)
                            if r.ply_file else None,
            'total_points': r.total_points,
            'num_clusters': r.num_clusters,
            'success':      r.success,
            'created_at':   r.created_at.isoformat(),
        } for r in qs]
        return Response(data)