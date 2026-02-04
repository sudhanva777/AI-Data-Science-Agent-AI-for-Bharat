"""
Unit tests for AI Data Science Employee v0.5 - Insights Agent
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_5.agent_core import (
    InsightsAgentV5,
    RuleEngine,
    OllamaClient,
    PIIDetector,
    ProcessingMode,
    Insight,
    ConfigLoader
)


class TestConfigLoader:
    """Test configuration loading."""
    
    def test_default_config_structure(self):
        """Default config should have required keys."""
        config = ConfigLoader.get_default_config()
        
        assert 'ollama' in config
        assert 'rule_engine' in config
        assert 'processing' in config
        
        assert config['ollama']['model'] == 'llama3.1:8b'
        assert config['processing']['enable_llm'] == True
    
    def test_load_config_missing_file(self):
        """Should return default config if file not found."""
        config = ConfigLoader.load_config(Path("/nonexistent/config.yaml"))
        
        assert config is not None
        assert 'ollama' in config


class TestPIIDetector:
    """Test PII detection."""
    
    def test_email_detection(self):
        """Should detect email patterns."""
        detector = PIIDetector(enabled=True)
        
        df = pd.DataFrame({
            'email': ['test@example.com', 'user@domain.org'],
            'name': ['John', 'Jane']
        })
        
        pii_cols = detector.detect_pii_columns(df)
        assert 'email' in pii_cols
    
    def test_mask_email(self):
        """Should mask email in text."""
        detector = PIIDetector(enabled=True)
        
        text = "Contact john@example.com for details"
        masked = detector.mask_pii(text)
        
        assert 'john@example.com' not in masked
        assert '[REDACTED_EMAIL]' in masked
    
    def test_disabled_detector(self):
        """Disabled detector should not detect anything."""
        detector = PIIDetector(enabled=False)
        
        df = pd.DataFrame({
            'email': ['test@example.com']
        })
        
        pii_cols = detector.detect_pii_columns(df)
        assert len(pii_cols) == 0


class TestRuleEngine:
    """Test rule-based insight generation."""
    
    @pytest.fixture
    def rule_engine(self):
        return RuleEngine({
            'correlation_threshold': 0.9,
            'variance_threshold': 0.01,
            'outlier_zscore': 3.0,
            'missing_threshold': 0.5
        })
    
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        return pd.DataFrame({
            'a': np.random.randn(100),
            'b': np.random.randn(100),
            'c': [1] * 100,  # Constant
            'd': np.random.randn(100)
        })
    
    def test_correlation_detection(self, rule_engine):
        """Should detect high correlations."""
        # Create perfectly correlated data
        df = pd.DataFrame({
            'x': range(100),
            'y': range(100)  # Perfect correlation with x
        })
        
        eda_summary = {
            'correlation_matrix': df.corr().to_dict()
        }
        
        insights = rule_engine._check_correlations(df, eda_summary)
        
        # Should detect the correlation
        assert len(insights) > 0
        assert any('correlation' in i.text.lower() for i in insights)
    
    def test_missing_data_detection(self, rule_engine):
        """Should detect high missing data."""
        df = pd.DataFrame({
            'complete': range(100),
            'incomplete': [None] * 60 + list(range(40))  # 60% missing
        })
        
        eda_summary = {}
        
        insights = rule_engine._check_missing_data(df, eda_summary)
        
        assert len(insights) > 0
        assert any('missing' in i.text.lower() for i in insights)
    
    def test_low_variance_detection(self, rule_engine, sample_df):
        """Should detect low variance columns."""
        eda_summary = {
            'variance': sample_df.var().to_dict()
        }
        
        insights = rule_engine._check_low_variance(sample_df, eda_summary)
        
        # Column 'c' is constant so variance = 0
        constant_insights = [i for i in insights if 'c' in i.source]
        assert len(constant_insights) > 0


class TestOllamaClient:
    """Test Ollama client."""
    
    def test_client_initialization(self):
        """Client should initialize with config."""
        config = {
            'base_url': 'http://localhost:11434',
            'model': 'llama3.1:8b',
            'timeout': 30
        }
        
        client = OllamaClient(config)
        
        assert client.model == 'llama3.1:8b'
        assert client.timeout == 30
    
    def test_availability_check_handles_errors(self):
        """Availability check should not raise on connection error."""
        client = OllamaClient({
            'base_url': 'http://localhost:99999'  # Invalid port
        })
        
        # Should return False, not raise exception
        result = client.is_available()
        assert result == False


class TestInsightsAgentV5:
    """Test main insights agent."""
    
    @pytest.fixture
    def agent(self):
        return InsightsAgentV5()
    
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        return pd.DataFrame({
            'customer_id': range(1000),
            'age': np.random.randint(18, 80, 1000),
            'purchase_amount': np.random.uniform(10, 500, 1000),
            'tenure_months': np.random.randint(1, 60, 1000)
        })
    
    def test_build_eda_summary(self, agent, sample_df):
        """Should build EDA summary from DataFrame."""
        summary = agent._build_eda_summary(sample_df)
        
        assert summary['row_count'] == 1000
        assert summary['column_count'] == 4
        assert 'summary_stats' in summary
        assert 'variance' in summary
    
    def test_processing_mode_determination(self, agent, sample_df):
        """Should determine appropriate processing mode."""
        # With LLM disabled
        agent.enable_llm = False
        mode = agent.determine_processing_mode(sample_df, {})
        assert mode == ProcessingMode.RULE_ONLY
        
        # Reset
        agent.enable_llm = True
    
    def test_generate_insights_returns_report(self, agent, sample_df):
        """Should return InsightsReport with insights."""
        # Force rule-only mode for testing
        agent.enable_llm = False
        
        report = agent.generate_insights(sample_df)
        
        assert report is not None
        assert 'insights' in report.to_dict()
        assert 'metadata' in report.to_dict()
        assert report.metadata['pipeline_version'] == 'v0.5'
    
    def test_fallback_generates_minimal_insight(self, agent):
        """Should generate fallback insight if no insights found."""
        # Empty dataframe with no issues
        df = pd.DataFrame({'x': [1, 2, 3]})
        
        agent.enable_llm = False
        report = agent.generate_insights(df)
        
        # Should have at least one insight (fallback)
        assert len(report.insights) >= 1
    
    def test_recommendations_generated(self, agent, sample_df):
        """Should generate recommendations from insights."""
        agent.enable_llm = False
        
        # Add some problematic data to generate insights
        sample_df['problematic'] = [None] * 600 + list(range(400))
        
        report = agent.generate_insights(sample_df)
        
        # Should have recommendations for high/critical insights
        high_critical = [i for i in report.insights if i.severity in ['high', 'critical']]
        if high_critical:
            assert len(report.recommendations) > 0


class TestIntegration:
    """Integration tests."""
    
    def test_full_pipeline_rule_only(self):
        """Run full pipeline in rule-only mode."""
        np.random.seed(42)
        
        # Create test data with known issues
        df = pd.DataFrame({
            'id': range(1000),
            'x': np.random.randn(1000),
            'y': range(1000),  # Perfect correlation with id
            'sparse': [None] * 600 + list(range(400))  # 60% missing
        })
        
        agent = InsightsAgentV5()
        agent.enable_llm = False  # Rule-only
        
        report = agent.generate_insights(df)
        
        # Validate report structure
        report_dict = report.to_dict()
        
        assert 'metadata' in report_dict
        assert 'insights' in report_dict
        assert 'recommendations' in report_dict
        assert 'summary' in report_dict
        
        # Should detect issues
        assert len(report_dict['insights']) > 0
        
        # Metadata should be complete
        assert report_dict['metadata']['processing_mode'] == 'rule'
        assert report_dict['metadata']['llm_used'] == False
        assert report_dict['metadata']['cost_usd'] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
